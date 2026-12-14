"""Research-critical checks: isolation, causality, gradients and LP feasibility."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from forecasting.data import Windows, validate_splits
from forecasting.model import PatchQuantile, pinball
from forecasting.dispatch import first_stage, scenarios, matrix
from electrohydrogen.config import Experiment
from electrohydrogen.lp import build_lp
from test_model import synthetic_data


class ForecastTests(unittest.TestCase):
    def test_split_overlap_rejected(self):
        with self.assertRaises(ValueError):
            validate_splits(dict(train_years=[2025], val_years=[2030], test_years=[2025]))

    def test_windows_and_past_only_scaling(self):
        with tempfile.TemporaryDirectory() as d:
            a = np.full((100, 6), .5, dtype='float32'); a[:, 4:] = 10
            np.save(Path(d)/'2025.npy', a)
            ds = Windows(d, [2025], 24, 12)
            x, y, _, origin = ds[0]
            self.assertEqual(origin, 24)
            self.assertEqual(len(ds), 65)
            np.testing.assert_allclose(x[:, 4:], 1)
            a[24:, 4:] = 1e9
            np.save(Path(d)/'2025.npy', a)
            np.testing.assert_array_equal(x, Windows(d, [2025], 24, 12)[0][0])

    def test_quantiles_bounds_gradients(self):
        for mixing in (False, True):
            model = PatchQuantile(context=48, horizon=12, patch_lengths=(6, 12),
                                  d_model=16, heads=2, layers=1, channel_mixing=mixing)
            p = model(torch.rand(2, 48, 6))
            self.assertEqual(p.shape, (2, 12, 4, 3))
            self.assertTrue(torch.all(p[..., 1:] >= p[..., :-1]))
            self.assertTrue(torch.all((p >= 0) & (p <= 1)))
            loss = pinball(p, torch.rand(2, 12, 4), (.1, .5, .9))
            loss.backward()
            self.assertTrue(all(v.grad is not None and torch.isfinite(v.grad).all() for v in model.parameters()))

    def test_level_context_distinguishes_flat_windows(self):
        torch.manual_seed(42)
        model = PatchQuantile(context=49, horizon=12, patch_lengths=(8, 12),
                              d_model=16, heads=2, layers=1, level_context=True).eval()
        prediction = model(torch.stack((torch.full((49, 6), 0.1), torch.full((49, 6), 0.8))))
        self.assertEqual(prediction.shape, (2, 12, 4, 3))
        self.assertFalse(torch.allclose(prediction[0], prediction[1]))
        prediction.mean().backward()
        self.assertGreater(model.level.weight.grad.abs().sum().item(), 0.)

    def test_joint_scenarios_keep_validation_trajectory(self):
        p = np.tile([.25, .5, .75], (4, 4, 1))
        residuals = np.arange(16).reshape(1, 4, 4)/100
        joint = scenarios(p, residuals, [.1,.5,.9], 3, np.random.default_rng(0))
        np.testing.assert_allclose(joint[0], .5+.5*residuals[0])
        self.assertEqual(joint.shape, (3, 4, 4))

    def test_scenario_lp_and_inventory(self):
        config = Experiment(hours=4).with_updates(technology={'electrolyser_efficiency': .5}, infrastructure={'hydrogen_link_mw_h2': 2})
        data = synthetic_data(config)
        initial = np.array([2.,3.])
        for risk in (0., .1):
            models = [build_lp(data, config, initial_inventory=initial, terminal_inventory=np.array([4.,4.])) for _ in range(2)]
            action = first_stage(models, risk=risk)
            self.assertEqual(len(action), 4)
            self.assertTrue(all(np.isfinite(list(action.values()))))


if __name__ == '__main__':
    unittest.main()
