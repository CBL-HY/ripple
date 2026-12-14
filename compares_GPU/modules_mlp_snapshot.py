import torch
from torch import nn
from collections import OrderedDict
import numpy as np
import math
from functools import partial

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
def sine_init(m):
    if isinstance(m, nn.Linear):
        num_input = m.weight.size(-1)
        m.weight.uniform_(-np.sqrt(6 / num_input) / 30, np.sqrt(6 / num_input) / 30)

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
def ripple_init(m, a, b, q=1.0):
    if isinstance(m, nn.Linear):
        u = b ** 2 * q
        A = 0.5 + a*b*math.exp(-u/2) + a*a/(4*q)*(-math.expm1(-2*u))
        B = 0.5 + a*b*math.exp(-u/2) + (a*b)**2/4*(1 + math.exp(-2*u))
        bound = math.sqrt(3 / (m.weight.size(-1) * math.sqrt(A * B)))
        m.weight.uniform_(-bound, bound)
        if m.bias is not None:
            m.bias.zero_()


class Ripple(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.a, self.b = a, b

    def forward(self, x):
        return torch.relu(x + self.a * torch.sin(self.b * x))


class Snake(nn.Module):
    def __init__(self, a=20):
        super().__init__()
        self.a = a
    def forward(self, x):
        return torch.sin(self.a * x)**2 / self.a + x

class Sine(nn.Module):
    def __init__(self, omega_0=30):
        super().__init__()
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
                         'sine': (Sine, sine_init),
                         'relu': (nn.ReLU, relu_init),
                         'snake': (Snake, snake_init),
                         'linear': (Linear, linear_init),
                         'relu_sine': (ReLUSine, relu_sine_init),
                         'relu_sine_scale': (ReLUSineScale, relu_sine_scale_init)}
        NoneLinear, wgt_init = nls_and_inits[nl.lower()]
        # Validate activation-specific arguments before constructing any layers.
        NoneLinear(**activation_kwargs)
        if nl.lower() == 'ripple':
            wgt_init = partial(wgt_init, a=activation_kwargs['a'], b=activation_kwargs['b'])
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


    def forward(self, input):
        return self.net(input)

    def forward_with_actiations(self, input):
        activations = OrderedDict()
        sublayer_names = ['input']
        x = input.clone().detach()
        activations['input'] = x
        for i, layer in enumerate(self.net):
            for j, sublayer in enumerate(layer):
                x = sublayer(x)
                activations[f"{sublayer.__class__}_{i}"] = x
                sublayer_names.append(f"layer {i}-{j}")
        return activations, sublayer_names
