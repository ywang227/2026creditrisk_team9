"""Pair A's week-4 hedge books (Stress Test and Hedging Standard v2.0, part 3).

Checks the published files in books/ against the standard's rules and check values, and pins
the standardised charge on each hedged book.
"""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "books"))
import core
import build_hedges

BOOKS = ROOT / "books"
MM = 1e6
PACKAGES = ["hedge_a", "hedge_a_sa", "hedge_b", "hedge_c", "hedge_b_eqcost", "hedge_c_eqcost"]


class HedgeBookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.universe, cls.base = core.load_inputs(ROOT / "data_v1")

    def test_full_book_is_base_plus_rows(self):
        for name in PACKAGES:
            book = pd.read_csv(BOOKS / f"{name}.csv")
            rows = pd.read_csv(BOOKS / f"{name}_rows.csv")
            self.assertEqual(len(book), len(self.base) + len(rows))
            self.assertEqual(list(book.position_id[:115]), list(self.base.position_id))
            np.testing.assert_allclose(book.notional_usd[:115], self.base.notional_usd)
            np.testing.assert_allclose(book.pnl_usd[115:], rows.pnl_usd)
            core.validate_inputs(self.universe, book)

    def test_hedge_rows_follow_the_standard(self):
        for name in PACKAGES:
            rows = pd.read_csv(BOOKS / f"{name}_rows.csv")
            self.assertTrue((rows.instrument == "CDS").all())
            self.assertTrue((rows.side == "BUY_PROTECTION").all())
            self.assertTrue((rows.direction == "SHORT").all())
            self.assertTrue((rows.maturity == "2031-12-20").all())
            np.testing.assert_allclose(rows.notional_signed_usd, -rows.notional_usd)
            np.testing.assert_allclose(rows.mv_usd, rows.pnl_usd)

    def test_package_contents_and_sizes(self):
        expected = {"hedge_a": {"RIG": 10, "SVC": 10, "MGM": 10, "ALLY": 20, "CZR": 10},
                    "hedge_a_sa": {"RIG": 10, "NBR": 10, "NCLH": 10, "CLF": 10, "NWL": 10},
                    "hedge_b": {"VENLNG": 10, "HOUS": 10, "CVNA": 10, "HST": 20, "KSS": 10}}
        for name, legs in expected.items():
            rows = pd.read_csv(BOOKS / f"{name}_rows.csv")
            self.assertEqual(list(rows.position_id), [f"H{k:03d}" for k in range(1, 6)])
            self.assertEqual(dict(zip(rows.issuer_id, rows.notional_usd / MM)), legs)
            self.assertTrue((rows.block == "Hedge").all())
        c = pd.read_csv(BOOKS / "hedge_c_rows.csv")
        self.assertEqual(len(c), 225)
        self.assertAlmostEqual(c[c.position_id.str.startswith("IDXIG")].notional_usd.sum(), 40.4 * MM)
        self.assertAlmostEqual(c[c.position_id.str.startswith("IDXHY")].notional_usd.sum(), 19.6 * MM)
        self.assertEqual((c.seniority == "SUBORDINATED").sum(), 2)

    def test_marks_match_the_standard(self):
        a = pd.read_csv(BOOKS / "hedge_a_rows.csv").set_index("issuer_id")
        rig = a.loc["RIG"]   # 150.652 bp on a 100 bp coupon
        self.assertAlmostEqual(rig.pnl_usd,
                               (rig.cds_spread_bp - 100) / 1e4 * build_hedges.rpv01(rig.cds_spread_bp)
                               * 10 * MM, places=4)
        c = pd.read_csv(BOOKS / "hedge_c_rows.csv")
        self.assertAlmostEqual(c[c.position_id.str.startswith("IDXIG")].pnl_usd.sum() / MM, -0.708, places=3)
        self.assertAlmostEqual(c[c.position_id.str.startswith("IDXHY")].pnl_usd.sum() / MM, -1.205, places=3)

    def test_costs_match_the_standard_check_values(self):
        costs = pd.read_csv(BOOKS / "hedge_costs.csv")
        total = costs.groupby("package").annual_cost_usd.sum() / MM
        for name, value in {"hedge_a": 0.807, "hedge_a_sa": 1.076, "hedge_b": 1.046,
                            "hedge_c": 0.917}.items():
            self.assertAlmostEqual(total[name], value, places=3)
        self.assertAlmostEqual(total["hedge_b_eqcost"], total["hedge_a"], places=6)
        self.assertAlmostEqual(total["hedge_c_eqcost"], total["hedge_a"], places=6)
        hy = costs[(costs.package == "hedge_c") & (costs.issuer_id == "CDX_HY")].spread_bp.iloc[0]
        self.assertAlmostEqual(hy, 343.4, places=1)
        b = pd.read_csv(BOOKS / "hedge_b_eqcost_rows.csv").notional_usd.sum() / MM
        self.assertAlmostEqual(b, 46.3, places=1)

    def test_top_five_overlap(self):
        o = pd.read_csv(BOOKS / "top_five_overlap.csv")
        self.assertEqual(list(o.gauss_incremental_var), ["RIG", "SVC", "MGM", "ALLY", "CZR"])
        self.assertEqual(list(o.sa_contribution), ["RIG", "NBR", "NCLH", "CLF", "NWL"])
        self.assertEqual(list(o.t_incremental_var), ["RIG", "SVC", "ALLY", "MGM", "NAVI"])


class StandardisedChargeOnHedgesTests(unittest.TestCase):
    def test_hedged_charges(self):
        universe, _ = core.load_inputs(ROOT / "data_v1")
        expected = {"hedge_a": 65.112, "hedge_a_sa": 65.006, "hedge_b": 66.467, "hedge_c": 71.053}
        for name, value in expected.items():
            book = pd.read_csv(BOOKS / f"{name}.csv")
            k = core.standardised_charge(universe, book)["summary"]["capital_usd"] / MM
            self.assertAlmostEqual(k, value, places=3)
            self.assertLess(k, 76.540)


if __name__ == "__main__":
    unittest.main()
