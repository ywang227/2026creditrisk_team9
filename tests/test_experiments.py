"""Checks for part_c_t/run_experiments.py, the runner that sends a book through all three engines.

Small simulations in a temporary folder; nothing here touches results/.
"""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import core
from part_c_t import compare_models
from part_c_t import run_experiments as runner

MM = 1e6


def hedge_rows(issuers):
    """Bought protection, 10 mm each, on the given book names."""
    return pd.DataFrame({
        "position_id": [f"TH{i}" for i in range(len(issuers))], "block": "Test hedge",
        "issuer_id": list(issuers), "instrument": "CDS", "side": "BUY_PROTECTION",
        "direction": "SHORT", "seniority": "SENIOR", "notional_usd": 10 * MM,
        "notional_signed_usd": -10 * MM, "pnl_usd": 0.0, "maturity": "2031-12-20"})


class ManifestTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.universe, self.positions = core.load_inputs(ROOT / "data_v1")

    def tearDown(self):
        self.tmp.cleanup()

    def spec(self, **kwargs):
        defaults = {"label": "test_book", "kind": "stress"}
        return runner.Experiment(**{**defaults, **kwargs})

    def test_reserved_and_malformed_specs_are_refused(self):
        hedge = self.dir / "hedge.csv"
        hedge_rows(["F"]).to_csv(hedge, index=False)
        for spec in [self.spec(label="base", universe=hedge),
                     self.spec(label="nu_12", universe=hedge),
                     self.spec(label="lgd75", universe=hedge),
                     self.spec(label="bad name", universe=hedge),
                     self.spec(kind="other", universe=hedge),
                     self.spec(),                                      # stress with no book
                     self.spec(kind="hedge"),                          # hedge with no rows
                     self.spec(kind="hedge", positions=hedge, add_positions=hedge)]:
            with self.subTest(spec=spec):
                with self.assertRaises(ValueError):
                    runner.check_experiment(spec)
        with self.assertRaises(FileNotFoundError):
            runner.check_experiment(self.spec(universe=self.dir / "missing.csv"))

    def test_a_downgrade_must_move_the_risk_weight(self):
        stale = self.universe.copy()
        name = stale.index[stale.rating_final == "BBB-"][0]
        stale.loc[name, "rating_final"] = "BB+"          # rw_sa left at 6%
        path = self.dir / "stale.csv"
        stale.to_csv(path, index=False)
        with self.assertRaises(ValueError):
            runner.build_book(self.spec(universe=path), self.universe, self.positions)

    def test_hedge_rows_are_added_and_checked(self):
        path = self.dir / "hedge.csv"
        hedge_rows(["F", "AMZN"]).to_csv(path, index=False)
        universe, book = runner.build_book(self.spec(kind="hedge", add_positions=path),
                                           self.universe, self.positions)
        self.assertEqual(len(book), len(self.positions) + 2)
        self.assertTrue((book.lgd_sa.tail(2) == 0.75).all())
        no_maturity = hedge_rows(["F"]).drop(columns="maturity")
        no_maturity.to_csv(path, index=False)
        with self.assertRaises(ValueError):
            runner.build_book(self.spec(kind="hedge", add_positions=path),
                              self.universe, self.positions)
        clash = hedge_rows(["F"]).assign(position_id="P001")
        clash.to_csv(path, index=False)
        with self.assertRaises(ValueError):
            runner.build_book(self.spec(kind="hedge", add_positions=path),
                              self.universe, self.positions)


class EndToEndTests(unittest.TestCase):
    """One manifest with a stress book and a hedge, through all three engines."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        folder = Path(cls.tmp.name)
        universe, positions = core.load_inputs(ROOT / "data_v1")
        downgraded = universe.copy()
        names = positions[positions.rating_final == "BBB-"].issuer_id.unique()[:3]
        bb_plus = universe.loc[universe.rating_final == "BB+", "pd_1y"].iloc[0]
        downgraded.loc[downgraded.issuer_id.isin(names), ["rating_final", "rw_sa", "pd_1y"]] = \
            ["BB+", 0.15, bb_plus]
        downgraded.to_csv(folder / "fallen.csv", index=False)
        cls.hedged = ["RIG", "SVC", "MGM"]
        hedge_rows(cls.hedged).to_csv(folder / "hedge.csv", index=False)
        (folder / "manifest.csv").write_text(
            "# test manifest\n"
            "label,kind,positions,universe,add_positions,hedge_cost_usd,description\n"
            f"fallen_test,stress,,{folder / 'fallen.csv'},,,three BBB- to BB+\n"
            f"hedge_test,hedge,,,{folder / 'hedge.csv'},300000,three HY names\n")
        cls.out = folder / "out"
        cls.process = subprocess.run(
            [sys.executable, str(ROOT / "part_c_t" / "run_experiments.py"),
             "--manifest", str(folder / "manifest.csv"), "--n-sims", "4000",
             "--n-bootstrap", "10", "--output-dir", str(cls.out)],
            capture_output=True, text=True, cwd=ROOT)
        cls.table = (pd.read_csv(cls.out / "experiments.csv")
                     if (cls.out / "experiments.csv").exists() else None)
        # Then the noise rule and the comparison tables, on the same folder.
        cls.paired_process = subprocess.run(
            [sys.executable, str(ROOT / "part_c_t" / "paired_intervals.py"),
             "--results-dir", str(cls.out), "--manifest", str(folder / "manifest.csv")],
            capture_output=True, text=True, cwd=ROOT)
        cls.compare_process = subprocess.run(
            [sys.executable, str(ROOT / "part_c_t" / "compare_models.py"),
             "--results-dir", str(cls.out), "--no-figures"],
            capture_output=True, text=True, cwd=ROOT)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_runs_and_writes_every_engine(self):
        self.assertEqual(self.process.returncode, 0, self.process.stderr)
        self.assertEqual(len(self.table), 6)
        for label in ["fallen_test", "hedge_test", "base"]:
            for model in ["SA", "GAUSS", "T"]:
                self.assertTrue((self.out / f"results_{model}_{label}.csv").exists())

    def test_downgrade_raises_the_standardised_charge(self):
        sa = self.table[(self.table.label == "fallen_test") & (self.table.model == "SA")].iloc[0]
        self.assertGreater(sa.change_usd, 0)
        self.assertAlmostEqual(sa.base_capital_usd / MM, 76.539823, places=5)

    def test_hedge_metrics_are_consistent(self):
        hedges = self.table[self.table.kind == "hedge"].set_index("model")
        self.assertTrue((hedges.capital_saved_usd > 0).all())
        np.testing.assert_allclose(hedges.capital_saved_usd,
                                   hedges.base_capital_usd - hedges.capital_usd)
        np.testing.assert_allclose(hedges.effectiveness,
                                   hedges.capital_saved_usd / hedges.base_capital_usd)
        np.testing.assert_allclose(hedges.efficiency, hedges.capital_saved_usd / 300000)
        np.testing.assert_allclose(hedges.hedge_notional_usd, 30 * MM)

    def test_paired_intervals_cover_every_copula_experiment(self):
        self.assertEqual(self.paired_process.returncode, 0, self.paired_process.stderr)
        paired = pd.read_csv(self.out / "paired_intervals.csv")
        experiments = paired[paired.kind != "assumption"]
        # Student-t only by default: the Gaussian results are Pair B's.
        self.assertEqual(sorted(zip(experiments.model, experiments.scenario)),
                         [("T", "fallen_test"), ("T", "hedge_test")])
        self.assertTrue(paired.matches_results.all())
        self.assertIn("gaussian_limit", set(paired.scenario))
        # The re-simulated change is the runner's change, to the dollar.
        runner_rows = self.table.set_index(["label", "model"])
        for row in experiments.itertuples():
            self.assertAlmostEqual(row.delta_var_usd,
                                   runner_rows.loc[(row.scenario, row.model), "change_usd"],
                                   places=3)
            self.assertLessEqual(row.diff_ci_lo_usd, row.diff_ci_hi_usd)

    def test_comparison_tables_carry_the_noise_rule(self):
        self.assertEqual(self.compare_process.returncode, 0, self.compare_process.stderr)
        changes = pd.read_csv(self.out / "change_in_capital.csv")
        student = changes[(changes.model == "T") & (changes.kind != "assumption")]
        self.assertTrue(student.noise.isin(["within simulation noise", "excludes zero"]).all())
        self.assertTrue(changes[changes.model.isin(["SA", "GAUSS"])].noise.isna().all())
        hedges = pd.read_csv(self.out / "hedge_comparison.csv").set_index("model")
        np.testing.assert_allclose(hedges.capital_saved_usd,
                                   hedges.base_capital_usd - hedges.hedged_capital_usd)
        self.assertAlmostEqual(hedges.loc["T", "saved_ci_lo_usd"],
                               -student[student.kind == "hedge"].diff_ci_hi_usd.iloc[0])
        self.assertTrue(hedges.rank_equal_notional.isna().all())   # not a standard package
        # The runner ran all three engines here, and books compare all of BOOK_MODELS.
        self.assertEqual(sorted(hedges.index), sorted(compare_models.BOOK_MODELS))
        self.assertNotIn("not compared", self.compare_process.stdout)
        np.testing.assert_allclose(hedges.annual_cost_usd, 300000)

    def test_a_base_run_with_other_settings_is_not_used(self):
        result = subprocess.run(
            [sys.executable, str(ROOT / "part_c_t" / "run_experiments.py"),
             "--label", "again", "--kind", "hedge",
             "--add-positions", str(Path(self.tmp.name) / "hedge.csv"),
             "--n-sims", "3000", "--n-bootstrap", "10", "--output-dir", str(self.out)],
            capture_output=True, text=True, cwd=ROOT)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("other settings", result.stderr)


class BookMethodTests(unittest.TestCase):
    """BOOK_MODELS decides which methods the stress-book and hedge comparison uses."""

    def setUp(self):
        self.table = pd.DataFrame(
            [{"model": m, "scenario": sc, "capital_usd": 1.0}
             for m in ["SA", "GAUSS", "T"] for sc in ["base", "lgd75", "hedge_a"]
             if not (m == "SA" and sc == "lgd75")])
        self.experiments = pd.DataFrame([{"label": "hedge_a", "kind": "hedge"}])

    def test_default_leaves_gaussian_books_out(self):
        kept = compare_models.book_methods(self.table, self.experiments, ["SA", "T"])
        books = kept[kept.scenario == "hedge_a"]
        self.assertEqual(sorted(books.model), ["SA", "T"])
        # The base book and assumption scenarios keep every method.
        self.assertIn("GAUSS", set(kept[kept.scenario.isin(["base", "lgd75"])].model))

    def test_all_three_once_gaussian_arrives(self):
        kept = compare_models.book_methods(self.table, self.experiments, ["SA", "GAUSS", "T"])
        self.assertEqual(sorted(kept[kept.scenario == "hedge_a"].model), ["GAUSS", "SA", "T"])

    def test_default_is_all_three(self):
        self.assertEqual(compare_models.BOOK_MODELS, ["SA", "GAUSS", "T"])


class HedgeTableTests(unittest.TestCase):
    """Ranks of the standard (section 3.6): equal notional, equal cost, (a-SA) unranked."""

    def setUp(self):
        saved = {  # capital saved, USD mm, by package and method
            "hedge_a": {"SA": 11, "GAUSS": 9, "T": 12},
            "hedge_a_sa": {"SA": 12, "GAUSS": 4, "T": 6},
            "hedge_b": {"SA": 10, "GAUSS": 2, "T": 3},
            "hedge_c": {"SA": 5, "GAUSS": 3, "T": 14},
            "hedge_b_eqcost": {"SA": 8, "GAUSS": 1, "T": 2},
            "hedge_c_eqcost": {"SA": 4, "GAUSS": 2.5, "T": 13},
        }
        base = {"SA": 76.5, "GAUSS": 71.4, "T": 115.8}
        rows = []
        for label, by_model in saved.items():
            for model, value in by_model.items():
                rows.append({"model": model, "scenario": label, "kind": "hedge",
                             "base_capital_usd": base[model] * MM,
                             "capital_usd": (base[model] - value) * MM,
                             "base_es_usd": np.nan if model == "SA" else 2 * base[model] * MM,
                             "es_usd": np.nan if model == "SA" else 2 * (base[model] - value) * MM,
                             "diff_ci_lo_usd": -value * MM - 1, "diff_ci_hi_usd": -value * MM + 1,
                             "noise": "excludes zero", "es_diff_ci_lo_usd": np.nan,
                             "es_diff_ci_hi_usd": np.nan, "es_noise": np.nan})
        self.hedges = compare_models.hedge_comparison(pd.DataFrame(rows))

    def ranks(self, model, column):
        table = self.hedges[self.hedges.model == model].set_index("label")[column]
        return table.dropna().astype(int).to_dict()

    def test_views_and_ranks(self):
        self.assertEqual(self.ranks("T", "rank_equal_notional"),
                         {"hedge_c": 1, "hedge_a": 2, "hedge_b": 3})
        self.assertEqual(self.ranks("T", "rank_equal_cost"),
                         {"hedge_c_eqcost": 1, "hedge_a": 2, "hedge_b_eqcost": 3})
        # (a-SA) saves the most SA capital but is not ranked: it is USD 50mm, not 60mm.
        self.assertEqual(self.ranks("SA", "rank_equal_notional"),
                         {"hedge_a": 1, "hedge_b": 2, "hedge_c": 3})
        self.assertTrue(self.hedges[self.hedges.label == "hedge_a_sa"]
                        .rank_equal_notional.isna().all())

    def test_ranking_agreement(self):
        ranking = compare_models.hedge_ranking(self.hedges).set_index(["view", "measure"])
        row = ranking.loc[("equal notional", "capital (VaR for copulas)")]
        self.assertEqual((row.sa_order, row.gauss_order, row.t_order),
                         ("a > b > c", "a > c > b", "c > a > b"))
        self.assertFalse(row.same_order)

    def test_saved_interval_is_the_change_interval_reversed(self):
        row = self.hedges[(self.hedges.label == "hedge_a") & (self.hedges.model == "T")].iloc[0]
        self.assertAlmostEqual(row.capital_saved_usd, 12 * MM)
        self.assertEqual((row.saved_ci_lo_usd, row.saved_ci_hi_usd), (12 * MM - 1, 12 * MM + 1))
        self.assertAlmostEqual(row.effectiveness_pct, 100 * 12 / 115.8)


if __name__ == "__main__":
    unittest.main()
