import unittest

import numpy as np
import torch
from scipy.integrate import trapezoid

from modules_mlp import (MLPNet, Ripple, RippleUngated, RippleSoftplus,
                         ripple_init, ripple_variant_init, ripple_variant_moments)


class RippleVariantTests(unittest.TestCase):
    def test_values_and_derivatives(self):
        x = torch.linspace(-2, 2, 31, dtype=torch.double, requires_grad=True)
        g = x + .25*torch.sin(5*x)
        torch.testing.assert_close(RippleUngated(.25, 5)(x), g)
        torch.testing.assert_close(RippleSoftplus(.25, 5, 2)(x),
                                   torch.nn.functional.softplus(g, beta=2))
        for activation in (RippleUngated(.25, 5), RippleSoftplus(.25, 5, 2)):
            self.assertTrue(torch.autograd.gradcheck(activation, (x,)))
            self.assertTrue(torch.autograd.gradgradcheck(activation, (x,)))
        torch.testing.assert_close(RippleSoftplus(.25, 5, 10000)(x),
                                   Ripple(.25, 5)(x), atol=7e-5, rtol=0)
        extreme = torch.tensor([-1000., 1000.], dtype=torch.double, requires_grad=True)
        y = RippleSoftplus(.25, 5)(extreme)
        self.assertTrue(torch.isfinite(y).all())
        self.assertTrue(torch.isfinite(torch.autograd.grad(y.sum(), extreme)[0]).all())

    def test_initialization(self):
        for mode in ('balanced', 'forward_first', 'backward_first'):
            original, ungated = torch.nn.Linear(8, 8), torch.nn.Linear(8, 8)
            torch.manual_seed(42)
            ripple_init(original, .25, 40, mode=mode)
            torch.manual_seed(42)
            ripple_variant_init(ungated, .25, 40, mode=mode)
            torch.testing.assert_close(ungated.weight, original.weight/2**.5)
        # Independent fine-grid integration checks high-frequency quadrature.
        x = np.linspace(-10, 10, 200001)
        density = np.exp(-x*x/2)/np.sqrt(2*np.pi)
        for beta in (1., 20.):
            g = x + .25*np.sin(40*x)
            f = np.logaddexp(0, beta*g)/beta
            derivative = (1+np.tanh(beta*g/2))/2*(1+10*np.cos(40*x))
            expected = [trapezoid(f*f*density, x), trapezoid(derivative**2*density, x)]
            np.testing.assert_allclose(ripple_variant_moments(.25, 40, variant='softplus', beta=beta),
                                       expected, rtol=1e-8)

    def test_parameters_and_custom_initialization(self):
        for beta in (0, -1, float('inf'), float('nan')):
            with self.assertRaises(ValueError):
                RippleSoftplus(.25, 40, beta)
        for name in ('ripple_ungated', 'ripple_softplus'):
            def custom(layer):
                if isinstance(layer, torch.nn.Linear):
                    torch.nn.init.constant_(layer.weight, .123)
            model = MLPNet(2, 1, 1, 8, name, a=.25, b=40, weight_init=custom)
            for layer in model.modules():
                if isinstance(layer, torch.nn.Linear):
                    torch.testing.assert_close(layer.weight, torch.full_like(layer.weight, .123))


if __name__ == '__main__':
    unittest.main()
