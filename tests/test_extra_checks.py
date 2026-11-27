"""Pair C's checks added after the professor's progress meeting (Nov 2026).

- Rating-neutral concentration books (part_c_t/build_rating_neutral_books.py):
  only concentration moves; the bond book's rating mix does not.
- Random-book selection check (part_c_t/random_books.py): the book builder must
  rebuild data_v1/portfolio.csv from the published bond list, and every random
  book must follow the same construction rules.
- compare_models.py: the like-for-like (LGD 75%) block split and the ES tornado.
"""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import core
from part_c_t import build_rating_neutral_books as rn
from part_c_t import compare_models
from part_c_t import random_books as rb

DATA, RESULTS = ROOT / "data_v1", ROOT / "results"
MM = 1e6


class RatingNeutralBookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.universe, cls.positions = core.load_inputs(DATA)
        cls.books = {issuer: rn.band_funded(cls.positions, issuer)[0]
                     for issuer in ["LEN", "BBY"]}

    def test_target_share_and_total_notional(self):
        for issuer, book in self.books.items():
            bonds = book[book.instrument == "BOND"]
            share = bonds.loc[bonds.issuer_id == issuer, "notional_usd"].sum() / bonds.notional_usd.sum()
            self.assertAlmostEqual(share, 0.20)
            self.assertAlmostEqual(book.notional_usd.sum(), self.positions.notional_usd.sum())

    def test_rating_mix_is_unchanged(self):
        base_rw, base_pd = rn.bond_mix(self.positions)
        for issuer, book in self.books.items():
            rw, pd_ = rn.bond_mix(book)
            self.assertAlmostEqual(rw, base_rw, places=12)
            self.assertAlmostEqual(pd_, base_pd, delta=0.0002)
            # Notional by risk weight is unchanged: money moved only inside the 6% band.
            by_rw = lambda b: b[b.instrument == "BOND"].groupby("rw_sa").notional_usd.sum()
            pd.testing.assert_series_equal(by_rw(book), by_rw(self.positions), check_dtype=False)

    def test_only_same_risk_weight_bonds_fund_it(self):
        for issuer, book in self.books.items():
            changed = book.notional_usd.to_numpy() != self.positions.notional_usd.to_numpy()
            moved = book[changed]
            self.assertTrue((moved.instrument == "BOND").all())
            self.assertTrue(np.allclose(moved.rw_sa, 0.06))
            basis = set(self.positions.loc[self.positions.basis_package, "issuer_id"])
            self.assertFalse(set(moved.issuer_id) & basis)
            self.assertEqual(len(moved), 40)           # the target + 39 funding bonds

    def test_published_files_match_the_builder(self):
        for tag, issuer in rn.TARGETS.items():
            path = ROOT / "part_c_t" / "extra_books" / f"conc_{tag}_20pct_bbbfund.csv"
            pd.testing.assert_frame_equal(pd.read_csv(path), self.books[issuer].reset_index(drop=True),
                                          check_dtype=False)

    def test_too_small_a_band_is_refused(self):
        with self.assertRaises(ValueError):
            rn.band_funded(self.positions, "LEN", share=0.45)


class RandomBookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.universe, cls.positions = core.load_inputs(DATA)
        cls.bonds, cls.cds = rb.read_market(DATA)
        cls.fin_block = rb.check_rebuild(DATA, cls.universe, cls.positions, cls.bonds, cls.cds)
        cls.books = rb.all_books(DATA, cls.universe, cls.bonds, cls.cds, cls.fin_block)

    def test_published_book_is_rebuilt(self):
        published = self.books["published"][1]
        columns = [c for c in rb.COLUMNS if c != "isin"]
        pd.testing.assert_frame_equal(published[columns], self.positions[columns],
                                      check_dtype=False)
        # The builder writes the ISIN itself, not the pandas method build_portfolio.py wrote.
        self.assertTrue(published.loc[published.instrument == "BOND", "isin"]
                        .str.fullmatch(r"[A-Z]{2}[A-Z0-9]{9}\d").all())

    def test_every_random_book_follows_the_rules(self):
        draws = pd.read_csv(DATA / "book_random.csv")
        self.assertEqual(len(self.books), 21)
        for name, (seed, book) in self.books.items():
            core.validate_inputs(self.universe, book)
            bonds = book[book.instrument == "BOND"]
            self.assertEqual(len(book), 115, name)
            self.assertEqual((bonds.rating_class == "IG").sum(), 60, name)
            self.assertEqual(book.notional_usd.sum(), 1150 * MM)
            sold = book[book.block == "Financials CDS block"]
            self.assertEqual(sorted(sold.issuer_id), sorted(self.fin_block))
            basis = book[book.block == "CDS-bond basis"]
            self.assertEqual(len(basis), 5)
            self.assertTrue(set(basis.issuer_id) <= set(bonds.issuer_id))
            self.assertFalse(set(basis.issuer_id) & set(self.fin_block))
            self.assertTrue((basis.cds_quote_type == "TWO_WAY").all())
            if name != "published":
                self.assertEqual(sorted(bonds.issuer_id),
                                 sorted(draws[draws.seed == seed].issuer_id))

    def test_summary_ranks_and_ranges(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            values = [10.0] + list(range(1, 21))        # published 10: rank 10 of 21
            table = pd.DataFrame({"book": ["published"] + [f"random_{i:02d}" for i in range(1, 21)],
                                  "capital_usd": values, "es_usd": np.nan})
            table.to_csv(folder / "random_books_SA.csv", index=False)
            (table.assign(capital_usd=[2 * v for v in values], es_usd=values)
             .to_csv(folder / "random_books_GAUSS.csv", index=False))
            summary = rb.summarise(folder).set_index("measure")
            row = summary.loc["SA charge"]
            self.assertEqual(row.published_rank_of_21, 10)
            self.assertTrue(row.published_inside_range)
            self.assertEqual((row.random_min, row.random_max), (1, 20))
            self.assertNotIn("Student-t VaR", summary.index)
            np.testing.assert_allclose(summary.loc["Gaussian VaR / SA", "random_median"], 2.0)

    def test_results_file_reproduces_the_base_run(self):
        path = RESULTS / "random_books_T.csv"
        if not path.exists():
            self.skipTest("random_books_T.csv not run yet")
        table = pd.read_csv(path).set_index("book")
        base = pd.read_csv(RESULTS / "results_T_base.csv").iloc[0]
        self.assertAlmostEqual(table.loc["published", "capital_usd"], base.var_usd, places=2)
        self.assertAlmostEqual(table.loc["published", "es_usd"], base.es_usd, places=2)


class CompareModelsAdditionsTests(unittest.TestCase):
    def test_like_for_like_blocks_add_up_to_the_lgd75_capital(self):
        blocks = compare_models.block_comparison(RESULTS, "lgd75")
        self.assertIsNotNone(blocks)
        total = blocks.set_index("block").loc["Total"]
        for model in ["SA", "GAUSS", "T"]:
            summary = pd.read_csv(RESULTS / f"results_{model}_lgd75.csv").iloc[0]
            self.assertAlmostEqual(total[f"{model.lower()}_capital_usd"] / MM,
                                   summary.capital_usd / MM, places=6)

    def test_missing_scenario_gives_none(self):
        self.assertIsNone(compare_models.block_comparison(RESULTS, "no_such_scenario"))

    def test_es_tornado_leaves_the_standardised_charge_out(self):
        changes = pd.DataFrame({
            "model": ["SA", "GAUSS", "T"], "scenario": ["x"] * 3, "label": ["x"] * 3,
            "kind": ["stress"] * 3, "change_usd": [5.0, 1.0, 2.0],
            "change_pct": [0.05, 0.01, 0.02], "es_change_pct": [np.nan, 0.03, 0.04],
            "noise": [np.nan, "excludes zero", "excludes zero"],
            "es_noise": [np.nan, "excludes zero", "within simulation noise"]})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tornado_es.png"
            compare_models.plot_tornado(changes, path, measure="es")
            self.assertTrue(path.exists())
        placed, _, _ = compare_models.grouped_rows(
            changes[changes.model != "SA"], "es_change_pct", ["x"], ["GAUSS", "T"],
            noise_column="es_noise")
        self.assertEqual([(m, f) for m, _, _, f in placed], [("GAUSS", False), ("T", True)])


if __name__ == "__main__":
    unittest.main()
