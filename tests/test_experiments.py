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

    def test_a_base_run_with_other_settings_is_not_used(self):
        result = subprocess.run(
            [sys.executable, str(ROOT / "part_c_t" / "run_experiments.py"),
             "--label", "again", "--kind", "hedge",
             "--add-positions", str(Path(self.tmp.name) / "hedge.csv"),
             "--n-sims", "3000", "--n-bootstrap", "10", "--output-dir", str(self.out)],
            capture_output=True, text=True, cwd=ROOT)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("other settings", result.stderr)


if __name__ == "__main__":
    unittest.main()
