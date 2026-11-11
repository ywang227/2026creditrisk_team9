"""Numerical checks for issuer netting, discrete tails and simulation."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import core as copula


def small_universe():
    return pd.DataFrame({
        "issuer_id": ["A", "B", "C", "D"],
        "sector": ["Tech", "Tech", "Energy", "Energy"],
        "pd_1y": [0.02, 0.10, 0.30, 0.60],
        "a": [0.3, 0.5, 0.2, 0.4], "b": [0.4, 0.2, 0.3, 0.1],
    })


def small_positions():
    return pd.DataFrame({
        "position_id": ["P1", "P2", "P3", "P4", "P5"],
        "issuer_id": ["A", "A", "B", "C", "D"],
        "instrument": ["BOND", "CDS", "CDS", "BOND", "CDS"],
        "direction": ["LONG", "SHORT", "LONG", "LONG", "SHORT"],
        "notional_usd": [100., 100., 80., 200., 50.],
        "notional_signed_usd": [100., -100., 80., 200., -50.],
        "pnl_usd": [-5., 2., -3., 10., 1.],
        "block": ["bonds", "hedges", "sold CDS", "bonds", "hedges"],
    })


class LossTests(unittest.TestCase):
    def test_current_value_to_default_and_same_issuer_netting(self):
        positions = small_positions()
        # First bond is worth 95 and recovers 40; its loss is 55.
        # Bought CDS is worth 2 and receives 60; its loss is -58.
        np.testing.assert_allclose(copula.position_losses(positions), [55, -58, 45, 130, -29])
        issuers = copula.prepare_issuers(small_universe(), positions)
        np.testing.assert_allclose(issuers.loss_if_default_usd, [-3, 45, 130, -29])
        self.assertEqual(issuers.loc[0, "issuer_id"], "A")
        defaults = np.array([[1, 0, 0, 0], [0, 1, 0, 1]], dtype=bool)
        np.testing.assert_allclose(copula.portfolio_losses(
            defaults, issuers.loss_if_default_usd.to_numpy(), batch_size=1), [-3, 16])

    def test_zero_exposure_names_stay_in_universe(self):
        positions = small_positions().query("issuer_id != 'C'")
        prepared = copula.prepare_issuers(small_universe(), positions)
        self.assertEqual(prepared.issuer_id.tolist(), ["A", "B", "C", "D"])
        self.assertEqual(prepared.loc[2, "loss_if_default_usd"], 0)

    def test_higher_lgd_uses_signed_exposures(self):
        losses = copula.position_losses(small_positions(), recovery=0.25)
        np.testing.assert_allclose(losses, [70, -73, 57, 160, -36.5])


class TailTests(unittest.TestCase):
    def test_discrete_var_and_fractional_tail_mass(self):
        cases = [
            ([-10, 0, 10, 10, 30], 0.5, 10, 18),
            ([-10, 0, 10, 10, 30], 0.8, 10, 30),
            ([-10, 0, 10, 10, 30], 0.99, 30, 30),
            ([5, 5, 5, 5], 0.6, 5, 5),
            ([-8, -4, -2, -1], 0.5, -4, -1.5),
        ]
        for losses, confidence, expected_var, expected_es in cases:
            with self.subTest(losses=losses, confidence=confidence):
                var, es = copula.var_es(losses, confidence)
                self.assertAlmostEqual(var, expected_var)
                self.assertAlmostEqual(es, expected_es)

    def test_tied_scenarios_share_tail_weight_and_hedges_stay_negative(self):
        issuers = pd.DataFrame({
            "issuer_id": ["A", "B", "H"], "sector": ["Tech", "Tech", "Energy"],
            "pd_1y": [.2, .2, .1], "loss_if_default_usd": [10., 10., -5.],
        })
        defaults = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 1]], dtype=bool)
        losses = defaults @ issuers.loss_if_default_usd.to_numpy()
        weights = copula.tail_weights(losses, .5)
        np.testing.assert_allclose(weights, [0, .25, .25, .5])
        result = copula.issuer_contributions(defaults, losses, issuers, .5)
        np.testing.assert_allclose(result.contribution_usd, [7.5, 7.5, -2.5])
        self.assertAlmostEqual(result.contribution_usd.sum(), copula.var_es(losses, .5)[1])

    def test_bootstrap_compression_matches_expanded_resamples(self):
        losses = np.array([-3., -3., 0., 0., 0., 7., 10., 10.])
        confidence, replications, seed = .65, 80, 904
        actual = copula.bootstrap_intervals(losses, confidence, replications, seed)
        # Expand the same random resamples, then use the separately checked ES.
        atoms, counts = np.unique(losses, return_counts=True)
        rng = np.random.default_rng(seed)
        expanded_estimates = []
        for _ in range(replications):
            sampled = rng.multinomial(len(losses), counts / len(losses))
            expanded_estimates.append(copula.var_es(np.repeat(atoms, sampled), confidence))
        expected = np.quantile(expanded_estimates, [.025, .975], axis=0)
        np.testing.assert_allclose(
            [actual["ci_lo_usd"], actual["ci_hi_usd"],
             actual["es_ci_lo_usd"], actual["es_ci_hi_usd"]],
            [expected[0, 0], expected[1, 0], expected[0, 1], expected[1, 1]])
        self.assertLessEqual(actual["ci_lo_usd"], actual["ci_hi_usd"])
        constant = copula.bootstrap_intervals(np.full(50, 7.), .9, 20, 1)
        np.testing.assert_allclose(list(constant.values()), 7.)

    def test_full_runner_issuer_and_block_allocations_match_es(self):
        result = copula.run_model(small_universe(), small_positions(), n_sims=4000,
                                  confidence=.95, n_bootstrap=20, batch_size=113)
        for table in ["issuers", "blocks"]:
            self.assertAlmostEqual(result[table].contribution_usd.sum(),
                                   result["summary"]["es_usd"], places=9)


class SimulationTests(unittest.TestCase):
    def test_seed_is_reproducible_across_batch_sizes(self):
        issuers = small_universe()
        first = copula.simulate_defaults(issuers, 1234, seed=6, batch_size=17)
        second = copula.simulate_defaults(issuers, 1234, seed=6, batch_size=10000)
        np.testing.assert_array_equal(first, second)
        self.assertFalse(np.array_equal(first, copula.simulate_defaults(issuers, 1234, seed=7)))

    def test_marginal_default_frequencies_and_probability_endpoints(self):
        issuers = small_universe()
        n = 100000
        defaults = copula.simulate_defaults(issuers, n, seed=29)
        p = issuers.pd_1y.to_numpy()
        tolerance = 6 * np.sqrt(p * (1 - p) / n) + 1 / n
        self.assertTrue(np.all(np.abs(defaults.mean(axis=0) - p) < tolerance))
        issuers["pd_1y"] = [0., 1., 0., 1.]
        endpoint = copula.simulate_defaults(issuers, 100, seed=29)
        np.testing.assert_array_equal(endpoint, np.tile([False, True, False, True], (100, 1)))

    def test_latent_correlations_match_market_and_sector_structure(self):
        latent = copula.draw_latent_variables(small_universe(), 150000,
                    np.random.default_rng(81), np.random.default_rng(82))
        target = [[1, .23, .06, .12], [.23, 1, .10, .20],
                  [.06, .10, 1, .11], [.12, .20, .11, 1]]
        np.testing.assert_allclose(np.corrcoef(latent, rowvar=False), target, atol=.015)
        np.testing.assert_allclose(latent.mean(axis=0), 0., atol=.015)
        np.testing.assert_allclose(latent.var(axis=0), 1., atol=.02)

    def test_loading_cap_preserves_ratio_without_mutating_input(self):
        original = small_universe()
        changed = copula.scale_loadings(original, 4.)
        self.assertTrue((changed.a ** 2 + changed.b ** 2 <= .9500000001).all())
        np.testing.assert_allclose(changed.a / changed.b, original.a / original.b)
        np.testing.assert_allclose(original.a, [.3, .5, .2, .4])
        zero = copula.scale_loadings(original, 0.)
        np.testing.assert_allclose(zero[["a", "b"]], 0.)


class StudentTTests(unittest.TestCase):
    def test_model_and_nu_must_agree(self):
        issuers = small_universe()
        rngs = lambda: (np.random.default_rng(1), np.random.default_rng(2))
        with self.assertRaises(ValueError):
            copula.default_thresholds([.1], model="GAUSS", nu=4)
        for bad_nu in [None, 0, -3, np.inf, np.nan, "4", True]:
            with self.subTest(nu=bad_nu):
                with self.assertRaises(ValueError):
                    copula.default_thresholds([.1], model="T", nu=bad_nu)
                with self.assertRaises(ValueError):
                    copula.draw_latent_variables(issuers, 10, *rngs(), model="T", nu=bad_nu)
                with self.assertRaises(ValueError):
                    copula.simulate_defaults(issuers, 10, model="T", nu=bad_nu)
        with self.assertRaises(ValueError):
            copula.draw_latent_variables(issuers, 10, *rngs(), model="GAUSS", nu=4)
        with self.assertRaises(ValueError):
            copula.simulate_defaults(issuers, 10, model="CLAYTON")

    def test_thresholds_are_t_quantiles(self):
        # Closed forms: nu=1 is Cauchy, tan(pi*(p-1/2)); nu=2 is (2p-1)/sqrt(2p(1-p)).
        p = np.array([.1, .25, .5, .9])
        np.testing.assert_allclose(copula.default_thresholds(p, "T", 1),
                                   np.tan(np.pi * (p - .5)), atol=1e-12)
        np.testing.assert_allclose(copula.default_thresholds(p, "T", 2),
                                   (2 * p - 1) / np.sqrt(2 * p * (1 - p)), atol=1e-12)
        # Fatter tails push a small-PD threshold further out than the normal one.
        self.assertLess(copula.default_thresholds(.001, "T", 4),
                        copula.default_thresholds(.001, "GAUSS"))
        np.testing.assert_allclose(copula.default_thresholds(p, "T", 1e9),
                                   copula.default_thresholds(p, "GAUSS"), atol=1e-7)

    def test_one_chi_square_scale_is_shared_by_the_whole_row(self):
        """The rule that is easy to break: never draw the scale per issuer."""
        issuers, n, nu = small_universe(), 500, 5
        gauss = copula.draw_latent_variables(
            issuers, n, np.random.default_rng(81), np.random.default_rng(82))
        student = copula.draw_latent_variables(
            issuers, n, np.random.default_rng(81), np.random.default_rng(82), "T", nu)
        # Same normals, so the ratio isolates the scale: one value per row.
        ratio = gauss / student
        np.testing.assert_allclose(ratio, ratio[:, :1] * np.ones(len(issuers)), rtol=1e-12)
        expected = np.sqrt(np.random.default_rng(82).chisquare(nu, size=(n, 1)) / nu)
        np.testing.assert_allclose(ratio[:, :1], expected, rtol=1e-12)
        self.assertGreater(np.ptp(ratio[:, 0]), .5)

    def test_seed_is_reproducible_across_batch_sizes(self):
        issuers = small_universe()
        first = copula.simulate_defaults(issuers, 1234, seed=6, batch_size=17, model="T", nu=4)
        second = copula.simulate_defaults(issuers, 1234, seed=6, batch_size=10000,
                                          model="T", nu=4)
        np.testing.assert_array_equal(first, second)
        other_nu = copula.simulate_defaults(issuers, 1234, seed=6, model="T", nu=8)
        self.assertFalse(np.array_equal(first, other_nu))

    def test_marginal_default_frequencies_are_unchanged(self):
        issuers = small_universe()
        n = 100000
        p = issuers.pd_1y.to_numpy()
        tolerance = 6 * np.sqrt(p * (1 - p) / n) + 1 / n
        for nu in [3, 9.55]:
            with self.subTest(nu=nu):
                defaults = copula.simulate_defaults(issuers, n, seed=29, model="T", nu=nu)
                self.assertTrue(np.all(np.abs(defaults.mean(axis=0) - p) < tolerance))
        issuers["pd_1y"] = [0., 1., 0., 1.]
        endpoint = copula.simulate_defaults(issuers, 100, seed=29, model="T", nu=3)
        np.testing.assert_array_equal(endpoint, np.tile([False, True, False, True], (100, 1)))

    def test_latent_correlation_is_kept_and_margins_are_t(self):
        nu, n = 12, 200000
        latent = copula.draw_latent_variables(small_universe(), n,
                    np.random.default_rng(81), np.random.default_rng(82), "T", nu)
        target = [[1, .23, .06, .12], [.23, 1, .10, .20],
                  [.06, .10, 1, .11], [.12, .20, .11, 1]]
        np.testing.assert_allclose(np.corrcoef(latent, rowvar=False), target, atol=.02)
        # A t_nu margin has variance nu / (nu - 2).
        np.testing.assert_allclose(latent.var(axis=0), nu / (nu - 2), atol=.03)

    def test_large_nu_recovers_the_gaussian_defaults(self):
        issuers = small_universe()
        gauss = copula.simulate_defaults(issuers, 50000, seed=6)
        student = copula.simulate_defaults(issuers, 50000, seed=6, model="T", nu=1e9)
        self.assertLess((gauss != student).mean(), 1e-4)

    def test_low_nu_clusters_defaults(self):
        """Same PDs, same correlation, more joint defaults: that is tail dependence."""
        issuers, n = small_universe(), 200000
        gauss = copula.simulate_defaults(issuers, n, seed=6)
        student = copula.simulate_defaults(issuers, n, seed=6, model="T", nu=3)
        # A (PD 2%) and B (PD 10%) defaulting together.
        joint_gauss = (gauss[:, 0] & gauss[:, 1]).mean()
        joint_student = (student[:, 0] & student[:, 1]).mean()
        self.assertGreater(joint_student, 1.3 * joint_gauss)

    def test_full_runner_allocations_match_es(self):
        result = copula.run_model(small_universe(), small_positions(), model="T", nu=5,
                                  n_sims=4000, confidence=.95, n_bootstrap=20, batch_size=113)
        self.assertEqual(result["summary"]["model"], "T")
        self.assertEqual(result["summary"]["nu"], 5)
        for table in ["issuers", "blocks"]:
            self.assertAlmostEqual(result[table].contribution_usd.sum(),
                                   result["summary"]["es_usd"], places=9)


class InputTests(unittest.TestCase):
    def test_rejects_invalid_portfolio_inputs(self):
        universe, positions = small_universe(), small_positions()
        invalid = [
            (universe.drop(columns="a"), positions),
            (pd.concat([universe, universe.iloc[:1]]), positions),
            (universe.assign(pd_1y=1.1), positions),
            (universe.assign(a=1., b=.5), positions),
            (universe.assign(a=np.nan), positions),
            (universe, positions.assign(issuer_id="UNKNOWN")),
            (universe, positions.assign(position_id="DUPLICATE")),
            (universe, positions.assign(direction="BUY")),
            (universe, positions.assign(notional_usd=0.)),
            (universe, positions.assign(notional_signed_usd=1.)),
            (universe, positions.assign(instrument="CDX")),
        ]
        for index, (bad_u, bad_p) in enumerate(invalid):
            with self.subTest(case=index), self.assertRaises(ValueError):
                copula.validate_inputs(bad_u, bad_p)

    def test_rejects_invalid_simulation_and_risk_parameters(self):
        for n, batch in [(0, 10), (1.5, 10), (10, 0)]:
            with self.subTest(n=n, batch=batch), self.assertRaises(ValueError):
                copula.simulate_defaults(small_universe(), n, batch_size=batch)
        for losses, confidence in [([], .9), ([np.nan], .9), ([1], 1), ([1], 0)]:
            with self.subTest(losses=losses, confidence=confidence), self.assertRaises(ValueError):
                copula.var_es(losses, confidence)
        with self.assertRaises(ValueError):
            copula.position_losses(small_positions(), recovery=-.1)
        with self.assertRaises(ValueError):
            copula.bootstrap_intervals(np.array([1., 2.]), n_bootstrap=1)


if __name__ == "__main__":
    unittest.main()
