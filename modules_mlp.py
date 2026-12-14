import torch
from torch import nn
from collections import OrderedDict
import numpy as np
import math
from functools import partial, lru_cache

@torch.no_grad()
def relu_init(m):
    if isinstance(m, nn.Linear):
        nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
        if m.bias is not None:
            nn.init.zeros_(m.bias)

@torch.no_grad()
def snake_init(m):
    if isinstance(m, nn.Linear):
        num_input = m.weight.size(-1)
        m.weight.uniform_(-np.sqrt(3 / num_input), np.sqrt(3 / num_input))

@torch.no_grad()
def sine_init(m, omega_0=30.0):
    """SIREN-style hidden/output initialization matched to the activation frequency."""
    if not math.isfinite(omega_0) or omega_0 <= 0:
        raise ValueError('omega_0 must be finite and positive')
    if isinstance(m, nn.Linear):
        num_input = m.weight.size(-1)
        bound = np.sqrt(6 / num_input) / omega_0
        m.weight.uniform_(-bound, bound)

@torch.no_grad()
def first_layer_sine_init(m):
    if isinstance(m, nn.Linear):
        num_input = m.weight.size(-1)
        m.weight.uniform_(-1 / num_input, 1 / num_input)

@torch.no_grad()
def linear_init(m):
    return snake_init(m)


@torch.no_grad()
def relu_sine_init(m):
    if isinstance(m, nn.Linear):
        num_input = m.weight.size(-1)
        h_moment2 = 1
        var = (2 - 1 / (2 * h_moment2)) / num_input
        bound = np.sqrt(3 * var)
        m.weight.uniform_(-bound, bound)


@torch.no_grad()
def relu_sine_scale_init(m):
    if isinstance(m, nn.Linear):
        num_input = m.weight.size(-1)
        var = (5 / 3) / num_input
        bound = np.sqrt(3 * var)
        m.weight.uniform_(-bound, bound)


@torch.no_grad()
def ripple_init(m, a, b, q=1.0, mode='balanced'):
    if isinstance(m, nn.Linear):
        u = b ** 2 * q
        A = 0.5 + a*b*math.exp(-u/2) + a*a/(4*q)*(-math.expm1(-2*u))
        B = 0.5 + a*b*math.exp(-u/2) + (a*b)**2/4*(1 + math.exp(-2*u))
        mode_factor = {'balanced': math.sqrt(A *B),
                       'forward_first': A,
                       'backward_first': B}
        bound = math.sqrt(3 / (m.weight.size(-1) * mode_factor[mode]))
        m.weight.uniform_(-bound, bound)
        if m.bias is not None:
            m.bias.zero_()


@torch.no_grad()
def gauss_init(m):
    """Keep PyTorch's default Linear initialization for Gaussian INRs."""
    return None


class Ripple(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.a, self.b = a, b

    def forward(self, x):
        return torch.relu(x + self.a * torch.sin(self.b * x))


class RippleUngated(Ripple):
    def __init__(self, a, b):
        if not all(math.isfinite(v) for v in (a, b)):
            raise ValueError('a and b must be finite')
        super().__init__(a, b)

    def forward(self, x):
        return x + self.a * torch.sin(self.b * x)


class RippleSoftplus(RippleUngated):
    def __init__(self, a, b, beta=1.0):
        super().__init__(a, b)
        if not math.isfinite(beta) or beta <= 0:
            raise ValueError('beta must be finite and positive')
        self.beta = beta

    def forward(self, x):
        # logaddexp avoids overflow without a hard linear threshold, preserving
        # smooth second derivatives for PDE losses.
        z = self.beta * super().forward(x)
        return torch.logaddexp(torch.zeros_like(z), z) / self.beta


@lru_cache(maxsize=128)
def ripple_variant_moments(a, b, q=1.0, variant='ungated', beta=1.0):
    """Return E[f(X)^2]/q and E[f'(X)^2], X ~ N(0,q).

    Softplus integrates Gaussian-weighted moments via scipy's adaptive integrator;
    split intervals resolve the sinusoid before estimating integration error.
    """
    RippleSoftplus(a, b, beta)
    if not math.isfinite(q) or q <= 0:
        raise ValueError('q must be finite and positive')
    if variant == 'ungated':
        u = b*b*q
        return (1 + 2*a*b*math.exp(-u/2) + a*a/(2*q)*(-math.expm1(-2*u)),
                1 + 2*a*b*math.exp(-u/2) + (a*b)**2/2*(1 + math.exp(-2*u)))
    if variant != 'softplus':
        raise ValueError('Unknown Ripple variant')
    from scipy.integrate import quad
    from scipy.special import expit
    sigma = math.sqrt(q)
    # Twelve standard deviations leave negligible Gaussian tail mass.
    intervals = max(1, math.ceil(24 * abs(b) * sigma / math.pi))
    if intervals > 100000:
        raise ValueError('Ripple frequency is too large for numerical initialization')
    points = np.linspace(-12, 12, intervals + 1)[1:-1]

    def integrand(t, derivative):
        x = sigma*t
        g = x + a*math.sin(b*x)
        value = (expit(beta*g)*(1+a*b*math.cos(b*x))) if derivative else np.logaddexp(0, beta*g)/beta/sigma
        return value*value*math.exp(-t*t/2)/math.sqrt(2*math.pi)

    moments = []
    for derivative in (False, True):
        value, error = quad(integrand, -12, 12, args=(derivative,), points=points,
                            limit=max(200, 4*intervals), epsabs=1e-10, epsrel=1e-9)
        if not math.isfinite(value) or error > max(1e-9, abs(value)*1e-8):
            raise ValueError('Softplus initialization quadrature did not converge')
        moments.append(value)
    return tuple(moments)


@torch.no_grad()
def ripple_variant_init(m, a, b, q=1.0, mode='balanced', variant='ungated', beta=1.0):
    if isinstance(m, nn.Linear):
        A, B = ripple_variant_moments(a, b, q, variant, beta)
        factor = {'balanced': math.sqrt(A*B), 'forward_first': A, 'backward_first': B}[mode]
        if not math.isfinite(factor) or factor <= 0:
            raise ValueError('Ripple initialization requires a positive finite moment')
        nn.init.uniform_(m.weight, -math.sqrt(3/(m.in_features*factor)),
                         math.sqrt(3/(m.in_features*factor)))
        if m.bias is not None:
            nn.init.zeros_(m.bias)


class Gauss(nn.Module):
    def __init__(self, scale=30.0):
        super().__init__()
        self.scale = scale

    def forward(self, x):
        return torch.exp(-(self.scale * x) ** 2)


class FINER(nn.Module):
    def __init__(self, omega_0=30.0, scale_req_grad=False, first_bias_scale=None):
        super().__init__()
        if not math.isfinite(omega_0) or omega_0 <= 0:
            raise ValueError('omega_0 must be finite and positive')
        if first_bias_scale is not None and (
                not math.isfinite(first_bias_scale) or first_bias_scale < 0):
            raise ValueError('first_bias_scale must be finite and nonnegative, or None')
        self.omega_0 = omega_0
        self.scale_req_grad = scale_req_grad
        self.first_bias_scale = first_bias_scale

    def forward(self, x):
        scale = x.abs() + 1
        if not self.scale_req_grad:
            scale = scale.detach()
        return torch.sin(self.omega_0 * scale * x)


class Snake(nn.Module):
    def __init__(self, a=20):
        super().__init__()
        self.a = a
    def forward(self, x):
        return torch.sin(self.a * x)**2 / self.a + x

class Sine(nn.Module):
    def __init__(self, omega_0=30):
        super().__init__()
        if not math.isfinite(omega_0) or omega_0 <= 0:
            raise ValueError('omega_0 must be finite and positive')
        self.omega_0 = omega_0
    def forward(self, x):
        return torch.sin(self.omega_0 * x)

class Linear(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, x):
        return x

class ReLUSine(nn.Module):
    def __init__(self, omega_0=30):
        super().__init__()
        self.omega_0 = omega_0
    def forward(self, x):
        return torch.relu(x + torch.sin(self.omega_0 * x))

class ReLUSineScale(nn.Module):
    def __init__(self, omege_0=30):
        super().__init__()
        self.omega_0 = omege_0
    def forward(self, x):
        return torch.relu(x + torch.sin(self.omega_0 * x) / self.omega_0)



class MLPNet(nn.Module):
    def __init__(self, in_features, out_features, num_hidden_layers, hidden_features, 
                 nl, weight_init=None, **activation_kwargs):
        super().__init__()

        nls_and_inits = {'ripple': (Ripple, ripple_init),
                         'ripple_ungated': (RippleUngated, partial(ripple_variant_init, variant='ungated')),
                         'ripple_softplus': (RippleSoftplus, partial(ripple_variant_init, variant='softplus')),
                         'gauss': (Gauss, gauss_init),
                         'finer': (FINER, sine_init),
                         'sine': (Sine, sine_init),
                         'relu': (nn.ReLU, relu_init),
                         'snake': (Snake, snake_init),
                         'linear': (Linear, linear_init),
                         'relu_sine': (ReLUSine, relu_sine_init),
                         'relu_sine_scale': (ReLUSineScale, relu_sine_scale_init)}
        NoneLinear, wgt_init = nls_and_inits[nl.lower()]

        if nl.lower() in ('ripple', 'ripple_ungated', 'ripple_softplus'):
            init_mode = activation_kwargs.pop('init_mode', 'balanced')

            wgt_init = partial(
                wgt_init,
                a=activation_kwargs['a'],
                b=activation_kwargs['b'],
                mode=init_mode
            )
            if nl.lower() == 'ripple_softplus':
                wgt_init = partial(wgt_init, beta=activation_kwargs.get('beta', 1.0))

        # Validate activation-specific arguments before constructing any layers.
        NoneLinear(**activation_kwargs)

        if nl.lower() in ('sine', 'finer'):
            wgt_init = partial(wgt_init, omega_0=activation_kwargs.get('omega_0', 30.0))

        if weight_init is not None:
            self.weight_init = weight_init
        else:
            self.weight_init = wgt_init

        self.net = []
        self.net.append(nn.Sequential(nn.Linear(in_features, hidden_features), 
                                      NoneLinear(**activation_kwargs)))
        for i in range(num_hidden_layers):
            self.net.append(nn.Sequential(nn.Linear(hidden_features, hidden_features),
                                          NoneLinear(**activation_kwargs)))
        self.net.append(nn.Sequential(nn.Linear(hidden_features, out_features)))
        self.net = nn.Sequential(*self.net)

        if self.weight_init is not None:
            self.net.apply(self.weight_init)

        # The output layer has no ReLU: use unit gain for its linear map.
        # Preserve explicitly supplied custom initialization.
        if nl.lower() == 'relu' and weight_init is None:
            nn.init.kaiming_normal_(self.net[-1][0].weight,
                                   mode='fan_in', nonlinearity='linear')

        if nl.lower() == "sine":
            self.net[0].apply(first_layer_sine_init)

        if nl.lower() == "finer":
            self.net[0].apply(first_layer_sine_init)
            first_bias_scale = activation_kwargs.get('first_bias_scale')
            if first_bias_scale is not None:
                with torch.no_grad():
                    self.net[0][0].bias.uniform_(-first_bias_scale, first_bias_scale)


    def forward(self, input):
        return self.net(input)

    def forward_with_activations(self, input):
        activations = OrderedDict()
        x = input
        activations['input'] = x
        for i, layer in enumerate(self.net):
            for j, sublayer in enumerate(layer):
                x = sublayer(x)
                if x.requires_grad:
                    x.retain_grad()
                activations[f"{sublayer.__class__.__name__}_{i}_{j}"] = x
        return activations
