"""Checks for the MAR22 standardised charge (Part A).

The three-name example is worked by hand in part_a_sa/sa_hand_example.xlsx and
in part_a_sa/README.md; the test below pins the engine to those numbers.
"""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import core

MM = 1e6


def three_name_universe():
    return pd.DataFrame({"issuer_id": ["X", "Y", "Z"], "issuer_name": ["X", "Y", "Z"],
                         "sector": ["Industrials", "Energy", "Financials"],
                         "rating_final": ["BBB", "BB", "A"], "rw_sa": [0.06, 0.15, 0.03]})


def three_name_positions():
    """X: long bond + partial bought protection (netting).
    Y: sold protection with 6 months left (maturity scaling).
    Z: bought protection with 2 months left (three-month floor; a short on
       a name not held, recognised only through the HBR)."""
    return pd.DataFrame({
        "position_id": ["H1", "H2", "H3", "H4"],
        "issuer_id": ["X", "X", "Y", "Z"],
        "block": ["bonds", "hedges", "sold CDS", "hedges"],
        "instrument": ["BOND", "CDS", "CDS", "CDS"],
        "direction": ["LONG", "SHORT", "LONG", "SHORT"],
        "seniority": ["SENIOR"] * 4, "lgd_sa": [0.75] * 4,
        "notional_usd": [10 * MM, 4 * MM, 5 * MM, 8 * MM],
        "notional_signed_usd": [10 * MM, -4 * MM, 5 * MM, -8 * MM],
        "pnl_usd": [-0.5 * MM, 0.1 * MM, 0.2 * MM, -0.1 * MM],
        "maturity_years": [5.0, 5.0, 0.5, 2 / 12]})


class HandExampleTests(unittest.TestCase):
    def setUp(self):
        self.r = core.standardised_charge(three_name_universe(), three_name_positions(), "hand")

    def test_position_jtd_and_maturity_scaling(self):
        p = self.r["positions"]
        # H1: 0.75*10 - 0.5 = 7.0; H2: -0.75*4 + 0.1 = -2.9
        # H3: 0.75*5 + 0.2 = 3.95, x 0.5 = 1.975; H4: -6 - 0.1 = -6.1, x 0.25 floor = -1.525
        np.testing.assert_allclose(p.jtd_usd / MM, [7.0, -2.9, 3.95, -6.1])
        np.testing.assert_allclose(p.maturity_weight, [1.0, 1.0, 0.5, 0.25])
        np.testing.assert_allclose(p.jtd_scaled_usd / MM, [7.0, -2.9, 1.975, -1.525])

    def test_obligor_netting_hbr_and_charge(self):
        s, i = self.r["summary"], self.r["issuers"].set_index("issuer_id")
        np.testing.assert_allclose(i.net_jtd_usd / MM, [4.1, 1.975, -1.525])
        hbr = 6.075 / 7.6
        self.assertAlmostEqual(s["hbr"], hbr, places=12)
        # 0.06*4.1 + 0.15*1.975 - HBR*0.03*1.525 = 0.54225 - 0.0365699 = 0.5056801
        expected = 0.06 * 4.1 + 0.15 * 1.975 - hbr * 0.03 * 1.525
        self.assertAlmostEqual(s["capital_usd"] / MM, expected, places=10)
        self.assertAlmostEqual(s["capital_usd"] / MM, 0.5056801, places=6)

    def test_attribution_adds_up(self):
        s = self.r["summary"]
        self.assertAlmostEqual(self.r["issuers"].contribution_usd.sum(), s["capital_usd"], places=4)
        self.assertAlmostEqual(self.r["blocks"].contribution_usd.sum(), s["capital_usd"], places=4)
        self.assertAlmostEqual(self.r["positions"].contribution_usd.sum(), s["capital_usd"], places=4)


class RuleTests(unittest.TestCase):
    def test_long_jtd_is_floored_at_zero_and_short_capped_at_zero(self):
        p = three_name_positions().iloc[[0, 3]].copy()
        p["pnl_usd"] = [-8 * MM, 7 * MM]   # bond at 20; protection worth more than LGD*N
        jtd = core.position_jtd(p)
        np.testing.assert_allclose(jtd.jtd_usd, [0.0, 0.0])

    def test_short_uses_signed_notional(self):
        # With an unsigned notional a bought CDS would show a zero JTD.
        jtd = core.position_jtd(three_name_positions())
        self.assertLess(jtd.jtd_usd.iloc[3], 0)

    def test_charge_is_floored_and_all_short_book_has_zero_hbr(self):
        p = three_name_positions().iloc[[3]]
        s = core.standardised_charge(three_name_universe(), p)["summary"]
        self.assertEqual(s["hbr"], 0.0)
        self.assertEqual(s["capital_usd"], 0.0)

    def test_senior_short_cannot_offset_a_subordinated_long(self):
        p = three_name_positions().iloc[[0, 1]].copy()
        p["seniority"], p["lgd_sa"] = ["SUBORDINATED", "SENIOR"], [1.0, 0.75]
        with self.assertRaises(ValueError):
            core.standardised_charge(three_name_universe(), p)

    def test_risk_weights_follow_mar22_table(self):
        self.assertEqual(core.risk_weight("BBB-"), 0.06)
        self.assertEqual(core.risk_weight("BB+"), 0.15)
        self.assertEqual(core.risk_weight("CCC+"), 0.50)
        universe, _ = core.load_inputs(ROOT / "data_v1")
        self.assertTrue((universe.rating_final.map(core.risk_weight) == universe.rw_sa).all())


class IndexTests(unittest.TestCase):
    def setUp(self):
        self.universe, _ = core.load_inputs(ROOT / "data_v1")
        self.members = pd.read_csv(ROOT / "data_v1" / "cdx_members.csv")

    def test_look_through_matches_weights_and_seniority(self):
        for index, n, sub in [("IG", 125, 0), ("HY", 100, 2)]:
            rows = core.decompose_index(self.members, self.universe, index, 100 * MM,
                                        "BUY_PROTECTION")
            self.assertEqual(len(rows), n)
            self.assertAlmostEqual(rows.notional_usd.sum(), 100 * MM)
            self.assertTrue((rows.direction == "SHORT").all())
            self.assertEqual((rows.seniority == "SUBORDINATED").sum(), sub)
            core.validate_inputs(self.universe.assign(), rows.assign(pnl_usd=0.0))


class BaseBookTests(unittest.TestCase):
    """Pins the published base number; the SA charge has no simulation noise."""

    def test_base_book(self):
        universe, positions = core.load_inputs(ROOT / "data_v1")
        s = core.standardised_charge(universe, positions)["summary"]
        self.assertAlmostEqual(s["capital_usd"] / MM, 76.539823, places=5)
        self.assertAlmostEqual(s["hbr"], 0.992, places=3)


if __name__ == "__main__":
    unittest.main()
