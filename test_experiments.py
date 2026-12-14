"""Small integration checks; checkpoints are confined to temporary directories."""
import copy
import json
import shutil
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
import tools
from modules_mlp import Ripple


class ExperimentTests(unittest.TestCase):
    def test_seeded_cache_reproducibility_and_resume(self):
        torch.set_num_threads(1)
        coords, target = tools.image_tensors(np.zeros((3, 4), dtype=np.float32))
        kwargs = dict(model=dict(in_features=2, out_features=1,
                                 num_hidden_layers=1, hidden_features=8),
                      num_steps=3, learning_rate=1e-4, coords=coords,
                      target=target, activation='sine')
        legacy = tools.make_config(**kwargs)
        self.assertEqual(legacy, tools.make_config(**kwargs, seed=None))
        self.assertNotIn('seed', legacy)
        configs = {str(seed): tools.make_config(**kwargs, seed=seed) for seed in (0, 1)}
        for config in configs.values():
            self.assertEqual({k: v for k, v in config.items() if k != 'seed'}, legacy)
        for invalid in (True, -1, 2**64, 1.5):
            with self.assertRaises(ValueError):
                tools.make_config(**kwargs, seed=invalid)
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            plan = tools.check_cache(configs, first)
            self.assertEqual(len({p['run_dir'] for p in plan.values()}), 2)
            rng_before = torch.get_rng_state().clone()
            models, losses = tools.run_models(plan, coords, target, 1, 100, devices=['cpu', 'cpu'])
            self.assertTrue(torch.equal(rng_before, torch.get_rng_state()))
            self.assertFalse(torch.equal(models['0'](coords), models['1'](coords)))
            # Reverse scheduling, use one worker, and perturb the external RNG.
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(987)
                reverse_plan = tools.check_cache(dict(reversed(list(configs.items()))), second)
                repeated, repeated_losses = tools.run_models(
                    reverse_plan, coords, target, 1, 100, devices=['cpu'])
            for name in configs:
                torch.testing.assert_close(models[name](coords), repeated[name](coords), rtol=0, atol=0)
                self.assertEqual(losses[name], repeated_losses[name])
            summary = tools.cache_summary(first, coords=coords, target=target)
            self.assertEqual(set(summary['seed']), {0, 1})
            self.assertTrue(summary['error'].isna().all())
            complete = tools.check_cache(configs, first)
            self.assertTrue(all(p['status'] == 'complete' for p in complete.values()))
            for p in plan.values():
                for filename in ('final.pt', 'latest.pt', 'step_000003.pt'):
                    (p['run_dir'] / filename).unlink()
            partial = tools.check_cache(configs, first)
            self.assertTrue(all(p['status'] == 'resume' for p in partial.values()))
            resumed, resumed_losses = tools.run_models(partial, coords, target, 1, 100, devices=['cpu'])
            for name in configs:
                torch.testing.assert_close(models[name](coords), resumed[name](coords), rtol=0, atol=0)
                self.assertEqual(losses[name], resumed_losses[name])

    def test_standalone_training_without_cache(self):
        img = np.full((3, 4), 0.5, dtype=np.float32)
        model = torch.nn.Linear(2, 1).double()
        with torch.no_grad():
            model.weight.zero_()
            model.bias.zero_()
        expected = copy.deepcopy(model)
        coords, target = tools.image_tensors(img)
        optimizer = torch.optim.Adam(expected.parameters(), lr=0.05)
        expected_losses = []
        for _ in range(10):
            optimizer.zero_grad(set_to_none=True)
            loss = ((expected(coords.double()) - target.double()) ** 2).mean()
            loss.backward()
            optimizer.step()
            expected_losses.append(loss.item())
        with patch.object(tools, 'check_cache', side_effect=AssertionError('cache read')), \
             patch.object(tools, 'save_checkpoint', side_effect=AssertionError('checkpoint')), \
             patch.object(torch, 'save', side_effect=AssertionError('file write')), \
             patch.object(torch, 'load', side_effect=AssertionError('file read')), \
             patch.object(Path, 'mkdir', side_effect=AssertionError('directory write')):
            trained, losses = tools.train_model(model, img, 10, 0.05)
        self.assertIs(trained, model)
        self.assertFalse(model.training)
        self.assertEqual(losses, expected_losses)
        self.assertLess(losses[-1], losses[0])
        torch.testing.assert_close(model(coords.double()), expected(coords.double()))

    def test_standalone_metrics(self):
        zero = np.zeros((2, 3), dtype=np.uint8)
        full = np.full((2, 3), 255, dtype=np.uint8)
        self.assertEqual(tools.compute_mse(zero, full), 255 ** 2)
        self.assertEqual(tools.compute_psnr(zero, full, data_range=255), 0)
        pred = torch.full((2, 3), 0.5, requires_grad=True)
        self.assertEqual(tools.compute_mse(pred, zero), 0.25)
        self.assertAlmostEqual(tools.compute_psnr(pred, zero), 6.020599913)
        self.assertEqual(tools.compute_psnr(zero, zero), 120)
        self.assertEqual(tools.compute_psnr(zero, zero, eps=0), float('inf'))
        self.assertIsNone(pred.grad)
        for target in (np.zeros((3, 2)), np.zeros((1, 3))):
            with self.assertRaises(ValueError):
                tools.compute_mse(zero, target)
        with self.assertRaises(ValueError):
            tools.compute_mse([], [])
        with self.assertRaises(ValueError):
            tools.compute_psnr(zero, zero, data_range=0)

    def test_mixed_batch_save_and_resume(self):
        torch.set_num_threads(1)
        coords = torch.linspace(-1, 1, 16).reshape(8, 2)
        target = coords[:, :1].square()
        specs = {'SIREN': ('sine', {}),
                 'Ungated': ('ripple_ungated', dict(a=.25, b=40)),
                 'Softplus': ('ripple_softplus', dict(a=.25, b=40, beta=2.0)),
                 'Ripple(1/5, 5)': ('ripple', dict(a=1/5, b=5)),
                 'Ripple(1/10, 10)': ('ripple', dict(a=1/10, b=10, hidden_features=12))}
        configs = {
            name: tools.make_config(
                dict(in_features=2, out_features=1, num_hidden_layers=1,
                     **{'hidden_features': 8, **params}),
                3, 1e-4, coords, target, activation=activation)
            for name, (activation, params) in specs.items()
        }
        with tempfile.TemporaryDirectory() as root:
            plan = tools.check_cache(configs, root)
            self.assertEqual(len({p['run_dir'] for p in plan.values()}), len(specs))
            # Two CPU workers exercise the same task partition and thread path as GPUs.
            models, losses = tools.run_models(plan, coords, target, 1, 100, devices=['cpu', 'cpu'])
            self.assertEqual(list(models), list(specs))
            for name, model in models.items():
                self.assertEqual(len(losses[name]), 3)
                self.assertTrue(all(torch.isfinite(torch.tensor(losses[name]))))
                saved = torch.load(plan[name]['run_dir'] / 'final.pt', weights_only=True)
                self.assertEqual(saved['config'], configs[name])
                self.assertEqual(json.loads((plan[name]['run_dir'] / 'config.json').read_text()), configs[name])
                if name == 'Softplus':
                    self.assertEqual(saved['config']['model']['beta'], 2.0)
                    self.assertEqual(model.net[0][1].beta, 2.0)
                if name != 'SIREN':
                    for layer in model.modules():
                        if isinstance(layer, Ripple):
                            self.assertEqual((layer.a, layer.b),
                                             (configs[name]['model']['a'], configs[name]['model']['b']))
            completed = tools.check_cache(configs, root)
            self.assertTrue(all(p['status'] == 'complete' for p in completed.values()))
            summary = tools.cache_summary(root, coords=coords, target=target)
            self.assertEqual(len(summary), len(specs))
            self.assertTrue(summary['seed'].isna().all())
            self.assertTrue(summary['complete'].all())
            self.assertTrue(summary['error'].isna().all())
            loaded = tools.load_model_by_ab(0.2 + 1e-12, 5, root)
            self.assertFalse(loaded.training)
            torch.testing.assert_close(loaded(coords), models['Ripple(1/5, 5)'](coords))
            row = summary[summary['b'] == 5].iloc[0]
            self.assertAlmostEqual(row['eval_mse'], ((loaded(coords) - target) ** 2).mean().item())
            self.assertEqual(row['loss_mse'], losses['Ripple(1/5, 5)'][-1])
            with self.assertRaises(LookupError):
                tools.load_model_by_ab(99, 99, root)
            duplicate_dir = Path(root) / 'duplicate'
            shutil.copytree(plan['Ripple(1/5, 5)']['run_dir'], duplicate_dir)
            with self.assertRaisesRegex(ValueError, 'Multiple matching'):
                tools.load_model_by_ab(0.2, 5, root)
            tools.load_model_by_ab(0.2, 5, run_dir=duplicate_dir)
            shutil.rmtree(duplicate_dir)
            broken = Path(root) / 'broken'
            broken.mkdir()
            (broken / 'latest.pt').write_bytes(b'broken')
            self.assertEqual(tools.cache_summary(root)['error'].notna().sum(), 1)
            shutil.rmtree(broken)
            restored, _ = tools.run_models(completed, coords, target, devices=['cpu'])
            for name in models:
                torch.testing.assert_close(restored[name](coords), models[name](coords))
            # Recover from an earlier saved step, including Adam state.
            for p in plan.values():
                for filename in ['final.pt', 'latest.pt', 'step_000003.pt']:
                    (p['run_dir'] / filename).unlink()
            partial = tools.check_cache(configs, root)
            self.assertTrue(all(p['status'] == 'resume' for p in partial.values()))
            resumed, resumed_losses = tools.run_models(partial, coords, target, 1, 100, devices=['cpu'])
            for name in models:
                torch.testing.assert_close(resumed[name](coords), models[name](coords), rtol=0, atol=0)
                self.assertEqual(resumed_losses[name], losses[name])
            duplicate = {'first': configs['SIREN'], 'second': copy.deepcopy(configs['SIREN'])}
            with self.assertRaisesRegex(ValueError, 'Duplicate experiment'):
                tools.check_cache(duplicate, root)


if __name__ == '__main__':
    unittest.main()
