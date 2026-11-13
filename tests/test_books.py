"""Pair A's week-3 stress books (Stress Test and Hedging Standard v1.2, section 6).

The books are rebuilt from data_v1 and compared with the files in books/, and the
standardised charge on them is checked against the closed forms it must follow.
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
import build_books

BOOKS = ROOT / "books"
FALLEN = ["AES", "ALLY", "ARW", "BA", "BAX", "CPB", "FCX", "ORCL", "OVV", "RDN"]


class BookFileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.universe, cls.positions = core.load_inputs(ROOT / "data_v1")

    def test_fallen_angel_universe(self):
        u = pd.read_csv(BOOKS / "fallen_angel_universe.csv")
        self.assertEqual(len(u), 225)
        hit = u.set_index("issuer_id").loc[FALLEN]
        self.assertTrue((hit.rating_final == "BB+").all())
        self.assertTrue((hit.rating_class == "HY").all())
        np.testing.assert_allclose(hit.rw_sa, 0.15)
        np.testing.assert_allclose(hit.pd_1y, 0.0026)
        np.testing.assert_allclose(u.rating_final.map(core.risk_weight), u.rw_sa)
        rest = ~u.issuer_id.isin(FALLEN)
        pd.testing.assert_frame_equal(u[rest].reset_index(drop=True),
                                      self.universe[rest.to_numpy()].reset_index(drop=True),
                                      check_dtype=False)

    def test_concentration_sizes(self):
        for tag, issuer in [("len", "LEN"), ("bby", "BBY")]:
            for size, share, other in [("05pct", 50e6, 9.596e6), ("10pct", 100e6, 9.091e6),
                                       ("20pct", 200e6, 8.081e6)]:
                book = pd.read_csv(BOOKS / f"conc_{tag}_{size}.csv")
                core.validate_inputs(self.universe, book)
                bonds = book[book.instrument == "BOND"]
                self.assertAlmostEqual(bonds.notional_usd.sum(), 1_000e6, places=0)
                self.assertAlmostEqual(book.notional_usd.sum(), 1_150e6, places=0)
                self.assertAlmostEqual(bonds[bonds.issuer_id == issuer].notional_usd.iloc[0], share)
                self.assertAlmostEqual(bonds[bonds.issuer_id != issuer].notional_usd.iloc[0] / 1e6,
                                       other / 1e6, places=3)

    def test_sector_book(self):
        book = pd.read_csv(BOOKS / "conc_sector_x2.csv")
        sector = book.issuer_id.map(self.universe.set_index("issuer_id").sector)
        bonds = book.instrument == "BOND"
        cd = bonds & (sector == "Consumer Discretionary")
        self.assertAlmostEqual(book[cd].notional_usd.sum(), 420e6, places=0)
        self.assertAlmostEqual(book[bonds].notional_usd.sum(), 1_000e6, places=0)
        self.assertAlmostEqual(book[bonds & ~cd].notional_usd.iloc[0] / 10e6, 580 / 790, places=10)

    def test_files_match_a_fresh_build(self):
        pd_table = pd.read_csv(ROOT / "data_v1" / "pd_table.csv").set_index("rating")
        fresh, _, _ = build_books.fallen_angel(self.universe, self.positions, pd_table)
        pd.testing.assert_frame_equal(fresh.reset_index(drop=True),
                                      pd.read_csv(BOOKS / "fallen_angel_universe.csv"),
                                      check_dtype=False)
        fresh, _, _ = build_books.single_name(self.positions, "LEN", 0.20)
        stored = pd.read_csv(BOOKS / "conc_len_20pct.csv")
        np.testing.assert_allclose(fresh.notional_usd, stored.notional_usd)
        np.testing.assert_allclose(fresh.pnl_usd, stored.pnl_usd)


class StandardisedChargeOnBooksTests(unittest.TestCase):
    """SA is linear in risk weights and notionals, so its moves have closed forms."""

    @classmethod
    def setUpClass(cls):
        cls.universe, cls.positions = core.load_inputs(ROOT / "data_v1")
        cls.base = core.standardised_charge(cls.universe, cls.positions)

    def test_fallen_angel_adds_nine_points_of_risk_weight(self):
        u = pd.read_csv(BOOKS / "fallen_angel_universe.csv")
        k = core.standardised_charge(u, self.positions, "fallen_angel")["summary"]["capital_usd"]
        net = self.base["issuers"].set_index("issuer_id").loc[FALLEN, "net_jtd_usd"].sum()
        self.assertAlmostEqual(k - self.base["summary"]["capital_usd"], 0.09 * net, places=2)
        self.assertAlmostEqual(k / 1e6, 84.428, places=3)

    def test_single_name_concentration_moves_sa_linearly_and_down(self):
        # Moving notional into a 6% name from a bond book whose average weight is higher
        # lowers K_SA: the standardised approach has no concentration term.
        k0 = self.base["summary"]["capital_usd"]
        moves = []
        for size in ["05pct", "10pct", "20pct"]:
            book = pd.read_csv(BOOKS / f"conc_len_{size}.csv")
            moves.append(core.standardised_charge(self.universe, book)["summary"]["capital_usd"] - k0)
        self.assertTrue(all(m < 0 for m in moves))
        # Linear in the share moved (4, 9, 19 points above 1%), up to the small change in HBR
        # that comes with the new long total.
        np.testing.assert_allclose(np.array(moves) / moves[0], [1, 9 / 4, 19 / 4], rtol=2e-3)


if __name__ == "__main__":
    unittest.main()
