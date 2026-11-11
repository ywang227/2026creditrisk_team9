"""Pin the published Gaussian and Student-t capital numbers on the real 225-issuer book.

tests/test_copula.py checks the computation rules on hand-computed toy books.
This file checks that the published deliverable still comes out of the code:

- FastRegressionTests run by default and take a few seconds at 20,000 scenarios.
- PublishedCapitalTests reproduce the 1,000,000-scenario numbers in the project
  report and take a minute or two, so they only run with MF772_SLOW=1:

      MF772_SLOW=1 python -m unittest tests.test_regression -v

The Student-t numbers were produced on Linux with numpy 2.5.3. They use the
same normal stream as the Gaussian ones plus one chi-square draw per scenario
from Generator.chisquare. The Gaussian numbers are known to reproduce on
Windows, macOS and Linux; the chi-square stream has only been run on the one
platform. If the Student-t tests fail somewhere the Gaussian tests pass, that
stream differs there: rerun part_c_t/run_t.py --scenario all in the team's
reference environment and pin its numbers here.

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

import numpy as np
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

# Student-t counterparts. The first five are Part B's scenarios at the estimated
# nu; nu_* is the base book at another nu. 1,000,000 scenarios, seed 772.
PUBLISHED_T_CAPITAL = {
    "base": (115_776_346, 163_309_731),
    "lgd75": (147_719_120, 208_535_945),
    "load_up25": (153_406_000, 222_375_852),
    "load_down25": (88_483_176, 119_357_379),
    "load_2020": (185_457_232, 267_221_014),
    "nu_4": (165_093_046, 234_630_661),
    "nu_8": (126_269_009, 175_660_034),
    "nu_15": (100_889_570, 139_143_530),
    "nu_30": (86_398_506, 118_913_899),
}
NU_SWEEP = {"nu_4": 4.0, "nu_8": 8.0, "nu_15": 15.0, "nu_30": 30.0}

# Characterisation baseline at 20,000 scenarios, as for FAST_CAPITAL. With 20
# tail observations these are not even ordered in nu; the 1,000,000 run is.
FAST_T_CAPITAL = {
    "base": (106_598_510, 154_077_629),
    "lgd75": (136_598_510, 196_227_629),
    "load_up25": (154_027_912, 203_608_684),
    "load_down25": (85_220_839, 110_745_473),
    "load_2020": (186_338_895, 244_730_673),
    "nu_4": (159_433_140, 255_041_671),
    "nu_8": (119_327_029, 173_021_566),
    "nu_15": (104_184_072, 131_651_075),
    "nu_30": (77_087_384, 105_881_708),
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


def student_t_cases(cases):
    """Every Student-t scenario as (universe, recovery, nu), keyed by name."""
    nu_hat = float(pd.read_csv(DATA_DIR / "nu_estimate.csv", index_col=0)
                   .iloc[:, 0].loc["nu_hat"])
    t_cases = {name: (changed, recovery, nu_hat)
               for name, (changed, recovery) in cases.items()}
    for name, nu in NU_SWEEP.items():
        t_cases[name] = (*cases["base"], nu)
    return t_cases


def capital(changed, positions, recovery, n_sims, model="GAUSS", nu=None):
    issuers = core.prepare_issuers(changed, positions, recovery)
    defaults = core.simulate_defaults(issuers, n_sims, SEED, model=model, nu=nu)
    losses = core.portfolio_losses(defaults, issuers.loss_if_default_usd.to_numpy())
    return core.var_es(losses)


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

    def test_student_t_capital_matches_the_characterisation_baseline(self):
        t_cases = student_t_cases(self.cases)
        for scenario, (expected_var, expected_es) in FAST_T_CAPITAL.items():
            with self.subTest(scenario=scenario):
                changed, recovery, nu = t_cases[scenario]
                var, es = capital(changed, self.positions, recovery, 20_000, "T", nu)
                self.assertAlmostEqual(var, expected_var, delta=1.0)
                self.assertAlmostEqual(es, expected_es, delta=1.0)

    def test_student_t_attribution_sums_to_es_on_the_real_book(self):
        changed, recovery, nu = student_t_cases(self.cases)["base"]
        result = core.run_model(changed, self.positions, scenario="base", model="T",
                                nu=nu, recovery=recovery, n_sims=20_000, seed=SEED,
                                n_bootstrap=30)
        es = result["summary"]["es_usd"]
        self.assertAlmostEqual(result["issuers"].contribution_usd.sum(), es, delta=0.01)
        self.assertAlmostEqual(result["blocks"].contribution_usd.sum(), es, delta=0.01)

    def test_student_t_starts_from_the_gaussian_normals(self):
        """Both models start from the same normals; only T reads the scale stream."""
        universe, positions = core.load_inputs(DATA_DIR)
        issuers = core.prepare_issuers(universe, positions)
        seeds = lambda: [np.random.default_rng(s)
                         for s in np.random.SeedSequence(SEED).spawn(2)]
        gauss = core.draw_latent_variables(issuers, 50, *seeds())
        student = core.draw_latent_variables(issuers, 50, *seeds(), "T", 9.5)
        ratio = gauss / student
        np.testing.assert_allclose(ratio, ratio[:, :1] * np.ones(len(issuers)), rtol=1e-9)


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

    def test_published_student_t_var_and_es(self):
        t_cases = student_t_cases(self.cases)
        simulated = {}
        for scenario, (expected_var, expected_es) in PUBLISHED_T_CAPITAL.items():
            with self.subTest(scenario=scenario):
                changed, recovery, nu = t_cases[scenario]
                var, es = capital(changed, self.positions, recovery, 1_000_000, "T", nu)
                simulated[scenario] = (var, es)
                self.assertAlmostEqual(var, expected_var, delta=1_000.0)
                self.assertAlmostEqual(es, expected_es, delta=1_000.0)
        # Capital falls towards the Gaussian number as nu grows:
        # nu 4 > 8 > nu_hat > 15 > 30 > Gaussian, in both VaR and ES.
        ladder = [simulated[name] for name in ["nu_4", "nu_8", "base", "nu_15", "nu_30"]]
        ladder.append(capital(*self.cases["base"][:1], self.positions,
                              self.cases["base"][1], 1_000_000))
        for column, measure in enumerate(["VaR", "ES"]):
            with self.subTest(ordered=measure):
                values = [row[column] for row in ladder]
                self.assertEqual(values, sorted(values, reverse=True))


if __name__ == "__main__":
    unittest.main()
