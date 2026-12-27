import json
import unittest
from pathlib import Path

import numpy as np

from approximation import make_environment
from pilot import solve
from strong_controls import budgeted_fit, empirical_sample, train


class StrongControlsTests(unittest.TestCase):
    def setUp(self):
        self.cfg = json.loads(
            (Path(__file__).parent / "configs/strong_controls.json").read_text()
        )
        self.x, self.p = make_environment(self.cfg, 90, "simple_help")

    def test_tabular_matches_independent_solver(self):
        q, _ = train(self.p, self.x, self.cfg, "tabular", {}, 90)
        expected, _, _, _ = solve(self.p, 8, 0.02)
        mask = np.isfinite(q)
        np.testing.assert_allclose(q[mask], expected[mask], atol=1e-12)

    def test_bootstrap_preserves_counts_and_terminal_stop(self):
        e, c = empirical_sample(self.p, 8, 91)
        np.testing.assert_array_equal(c.sum(axis=-1), np.full(c.shape[:-1], 8))
        np.testing.assert_allclose(e.sum(axis=-1), 1)
        self.assertTrue(np.all(e[:, :, 2, -1] == 1))

    def test_fixed_member_replay_and_masks(self):
        e, _ = empirical_sample(self.p, 2, 92)
        for method in self.cfg["methods"]:
            spec = {"width": 20, "ridge": 0.01, "scale": 1.0}
            q, pol, d = budgeted_fit(
                e, self.x, 2, self.cfg, method, spec, 93, 0.02, members=2
            )
            qr, pr, _ = budgeted_fit(
                e, self.x, 2, self.cfg, method, spec, 93, 0.02, members=2
            )
            np.testing.assert_array_equal(q, qr)
            np.testing.assert_array_equal(pol, pr)
            self.assertFalse(np.any(pol[:, :, 0] == 1))
            self.assertEqual(d["members"], 2)

    def test_kernel_zero_ridge_approaches_tabular(self):
        e, _ = empirical_sample(self.p, 8, 94)
        q, _ = train(
            e, self.x, self.cfg, "direct_kernel", {"scale": 0.1, "ridge": 1e-10}, 94
        )
        tab, _ = train(e, self.x, self.cfg, "tabular", {}, 94)
        mask = np.isfinite(q)
        np.testing.assert_allclose(q[mask], tab[mask], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
