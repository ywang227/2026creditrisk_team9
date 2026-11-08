"""Pin the published Gaussian capital numbers against the real 225-issuer book.

tests/test_copula.py checks the computation rules on hand-computed toy books.
This file checks that the published deliverable still comes out of the code:

- FastRegressionTests run by default and take a few seconds at 20,000 scenarios.
- PublishedCapitalTests reproduce the 1,000,000-scenario numbers in the project
  report and take about a minute, so they only run with MF772_SLOW=1:

      MF772_SLOW=1 python -m unittest tests.test_regression -v

Bootstrap confidence intervals are deliberately NOT pinned to the published
values. Measured 2026-11-08: the same code and seed give VaR CI
[70.132, 72.428] and ES CI [92.634, 96.892] USD mm under
numpy 2.4.4 / pandas 3.0.2 on macOS, against the published Windows
[70.132, 72.448] and [92.868, 96.630]. VaR and ES themselves reproduce exactly,
because they only compare and partition losses, while the bootstrap draws from
a multinomial. Pinning the intervals would fail on one platform or the other,
so only their structural relationship to VaR and ES is asserted here.
"""
import os
import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import core

DATA_DIR = ROOT / "data_v1"
SEED = 772

# 99.9% VaR and ES in USD, 1,000,000 scenarios, seed 772, from the project report.
PUBLISHED_CAPITAL = {
    "base": (71_368_144, 94_830_321),
    "lgd75": (90_868_144, 120_843_410),
    "load_up25": (114_977_182, 159_236_524),
    "load_down25": (43_972_500, 54_653_043),
    "load_2020": (146_460_009, 205_583_725),
}

# Captured from this code at 20,000 scenarios, seed 772: a characterisation
# baseline that a refactor must not move. These are not reportable numbers --
# 20,000 scenarios put only 20 observations in the 99.9% tail.
FAST_CAPITAL = {
    "base": (68_899_000, 93_505_212),
    "lgd75": (88_101_309, 118_857_930),
    "load_up25": (108_005_416, 158_486_638),
    "load_down25": (44_688_800, 50_128_624),
    "load_2020": (138_586_403, 192_042_076),
}

SLOW = os.environ.get("MF772_SLOW") == "1"


def scenario_universes():
    """The five published scenarios as (universe, recovery), keyed by name."""
    universe, positions = core.load_inputs(DATA_DIR)
    equity = pd.read_csv(DATA_DIR / "inputs" / "equity_weekly.csv",
                         parse_dates=["date"]).set_index("date")
    cases = {
        "base": (universe, 0.40),
        "lgd75": (universe, 0.25),
        "load_up25": (core.scale_loadings(universe, 1.25), 0.40),
        "load_down25": (core.scale_loadings(universe, 0.75), 0.40),
        "load_2020": (core.stress_2020_loadings(universe, equity), 0.40),
    }
    return cases, positions


class FastRegressionTests(unittest.TestCase):
    """Cheap checks on the real book, run on every test invocation."""

    @classmethod
    def setUpClass(cls):
        cls.cases, cls.positions = scenario_universes()

    def test_scenario_capital_matches_the_characterisation_baseline(self):
        for scenario, (expected_var, expected_es) in FAST_CAPITAL.items():
            with self.subTest(scenario=scenario):
                changed, recovery = self.cases[scenario]
                issuers = core.prepare_issuers(changed, self.positions, recovery)
                defaults = core.simulate_defaults(issuers, 20_000, SEED)
                losses = core.portfolio_losses(
                    defaults, issuers.loss_if_default_usd.to_numpy())
                var, es = core.var_es(losses)
                self.assertAlmostEqual(var, expected_var, delta=1.0)
                self.assertAlmostEqual(es, expected_es, delta=1.0)

    def test_attribution_sums_to_es_on_the_real_book(self):
        """test_copula.py checks this on four names; the real book has 225."""
        changed, recovery = self.cases["base"]
        result = core.run_model(changed, self.positions, scenario="base",
                                recovery=recovery, n_sims=20_000, seed=SEED,
                                n_bootstrap=30)
        es = result["summary"]["es_usd"]
        self.assertAlmostEqual(result["issuers"].contribution_usd.sum(), es, delta=0.01)
        self.assertAlmostEqual(result["blocks"].contribution_usd.sum(), es, delta=0.01)

    def test_full_universe_is_kept_in_a_fixed_order(self):
        """Common random numbers across scenarios depend on this."""
        universe, positions = core.load_inputs(DATA_DIR)
        issuers = core.prepare_issuers(universe, positions)
        self.assertEqual(len(issuers), 225)
        self.assertEqual(issuers.issuer_id.tolist(), sorted(universe.issuer_id))
        # Names with no position stay in, carrying zero loss.
        unused = set(universe.issuer_id) - set(positions.issuer_id)
        self.assertTrue(unused)
        zero = issuers[issuers.issuer_id.isin(unused)].loss_if_default_usd
        self.assertTrue((zero == 0).all())

    def test_bootstrap_intervals_bracket_the_point_estimates(self):
        """The interval values are platform dependent; this relationship is not."""
        changed, recovery = self.cases["base"]
        result = core.run_model(changed, self.positions, scenario="base",
                                recovery=recovery, n_sims=20_000, seed=SEED,
                                n_bootstrap=30)
        info = result["summary"]
        self.assertLessEqual(info["ci_lo_usd"], info["var_usd"])
        self.assertLessEqual(info["var_usd"], info["ci_hi_usd"])
        self.assertLessEqual(info["es_ci_lo_usd"], info["es_usd"])
        self.assertLessEqual(info["es_usd"], info["es_ci_hi_usd"])
        self.assertLessEqual(info["var_usd"], info["es_usd"])


@unittest.skipUnless(SLOW, "set MF772_SLOW=1 to reproduce the 1,000,000 scenario run")
class PublishedCapitalTests(unittest.TestCase):
    """Reproduce the exact numbers quoted in the report. About 65 seconds."""

    @classmethod
    def setUpClass(cls):
        cls.cases, cls.positions = scenario_universes()

    def test_published_var_and_es(self):
        for scenario, (expected_var, expected_es) in PUBLISHED_CAPITAL.items():
            with self.subTest(scenario=scenario):
                changed, recovery = self.cases[scenario]
                issuers = core.prepare_issuers(changed, self.positions, recovery)
                defaults = core.simulate_defaults(issuers, 1_000_000, SEED)
                losses = core.portfolio_losses(
                    defaults, issuers.loss_if_default_usd.to_numpy())
                var, es = core.var_es(losses)
                self.assertAlmostEqual(var, expected_var, delta=1_000.0)
                self.assertAlmostEqual(es, expected_es, delta=1_000.0)


if __name__ == "__main__":
    unittest.main()
