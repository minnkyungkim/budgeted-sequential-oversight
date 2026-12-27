"""Offline tests in the Study 3 environment."""

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "studies/03_mechanism_analysis"))
import common as c

sys.path.append(str(root / "studies/04_alfworld"))
import llm


class Studies(unittest.TestCase):
    def test_budget_and_oracle(self):
        for g in c.names:
            reg, _, train, tasks = c.dataset(g, 0, 250)
            for row in train:
                np.testing.assert_array_equal(row["n_b"], row["b"] - row["a"])
                self.assertTrue((row["n_b"] >= 0).all())
            values = [c.env.evaluate(*tasks, reg, b)[0] for b in range(3)]
            self.assertTrue((np.diff(values, axis=0) >= -1e-12).all())

    def test_ties(self):
        class NearTie:
            def q(self, t, state, b, a):
                return np.full(len(b), a * 1e-12)

        reg, _, _, tasks = c.dataset("p0.9", 0, 250)
        self.assertAlmostEqual(
            c.evaluate(NearTie(), reg, tasks)[0],
            c.env.evaluate(*tasks, reg, 0)[0].mean(),
        )

    def test_equivalence_and_ablation(self):
        key = ("p0.9", 0, 250)
        matched = {r[3]: r for r in c.job((*key, 2))}
        variants = {r[3]: r for r in c.job((*key, 4))}
        self.assertLess(matched["ridge_split"][-2], 1e-8)
        self.assertEqual(matched["ridge_split"][-1], 0)
        for name, flags in [("BSO", "ZPMR"), ("none", "none")]:
            self.assertAlmostEqual(
                matched[name][4], variants["flags_" + flags][4], places=10
            )

    def test_live_helper_disabled(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "disabled"):
                llm.ClaudeHelper("test")
