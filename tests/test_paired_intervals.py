"""The noise rule's paired-difference interval (standard v2.0, section 1.3), Part C's code."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import core
from part_c_t import paired_intervals as paired


class PairedIntervalTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(5)
        self.base = rng.exponential(1.0, 20_000) * (rng.random(20_000) < 0.05)

    def test_same_indices_for_both_runs(self):
        # Reference: the loop of the original run_t_paired_stress.py, base and
        # scenario evaluated on one draw of indices per replicate.
        scenario = self.base * 1.1 + 0.01 * np.random.default_rng(6).random(len(self.base))
        rng = np.random.default_rng(773)
        deltas = np.empty((40, 2))
        for k in range(40):
            rows = rng.integers(len(self.base), size=len(self.base))
            deltas[k] = (np.asarray(core.var_es(scenario[rows], 0.99))
                         - np.asarray(core.var_es(self.base[rows], 0.99)))
        low, high = np.quantile(deltas, [0.025, 0.975], axis=0)
        got = paired.paired_change_intervals(self.base, scenario, 0.99, 40, 773)
        np.testing.assert_allclose([got["diff_ci_lo_usd"], got["es_diff_ci_lo_usd"]], low)
        np.testing.assert_allclose([got["diff_ci_hi_usd"], got["es_diff_ci_hi_usd"]], high)

    def test_cached_base_replicates_change_nothing(self):
        scenario = self.base * 0.9
        cached = paired.paired_replicates(self.base, 0.99, 30, 773)
        self.assertEqual(paired.paired_change_intervals(self.base, scenario, 0.99, 30, 773),
                         paired.paired_change_intervals(self.base, scenario, 0.99, 30, 773,
                                                        base_replicates=cached))

    def test_labels(self):
        same = paired.paired_change_intervals(self.base, self.base.copy(), 0.99, 20, 773)
        self.assertEqual((same["diff_ci_lo_usd"], same["diff_ci_hi_usd"]), (0.0, 0.0))
        self.assertEqual(same["noise"], "within simulation noise")
        # A constant shift moves every replicate by exactly that amount.
        shifted = paired.paired_change_intervals(self.base, self.base + 2.0, 0.99, 20, 773)
        self.assertAlmostEqual(shifted["diff_ci_lo_usd"], 2.0)
        self.assertAlmostEqual(shifted["es_diff_ci_hi_usd"], 2.0)
        self.assertEqual((shifted["noise"], shifted["es_noise"]), ("excludes zero",) * 2)

    def test_runs_must_pair_up(self):
        with self.assertRaises(ValueError):
            paired.paired_change_intervals(self.base, self.base[:-1], 0.99, 20, 773)
        with self.assertRaises(ValueError):
            paired.paired_change_intervals(self.base, self.base, 0.99, 20, 773,
                                           base_replicates=np.zeros((10, 2)))

    def test_losses_are_the_engines(self):
        universe, positions = core.load_inputs(ROOT / "data_v1")
        result = core.run_model(universe, positions, model="T", nu=9.5, n_sims=3000,
                                n_bootstrap=2)
        np.testing.assert_array_equal(
            paired.simulate_losses(universe, positions, "T", 9.5, n_sims=3000), result["losses"])


if __name__ == "__main__":
    unittest.main()
