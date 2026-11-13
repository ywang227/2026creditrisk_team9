"""Build the week-3 stress books (Stress Test and Hedging Standard v1.2, section 6).

Writes, next to this file:
    fallen_angel_universe.csv          225 issuers; the book's 10 BBB- names at BB+   (S1)
    conc_len_05pct.csv ... _20pct.csv  Lennar bond at 5 / 10 / 20% of bond notional  (S2, S3)
    conc_bby_05pct.csv ... _20pct.csv  Best Buy bond, same sizes                      (S2, S3)
    conc_sector_x2.csv                 Consumer Discretionary bonds doubled           (S4)

Every book starts from data_v1/ (read-only) and changes one input. Concentration
books rescale notional_usd, notional_signed_usd, mv_usd and pnl_usd of bond rows
together, so prices are unchanged; CDS rows are untouched and total notional
stays at USD 1,150mm. The fallen-angel universe moves rating_final, rating_band,
rating_class, rw_sa and pd_1y together; positions are unchanged.

Run from the repository root:  python books/build_books.py
Then:  python part_c_t/run_experiments.py --manifest part_c_t/experiments_manifest.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import load_inputs, risk_weight, validate_inputs

DATA, BOOKS = ROOT / "data_v1", ROOT / "books"

FALLEN_TO = "BB+"                                   # S1: one notch, BBB- -> BB+
CONC_NAMES = {"len": "LEN", "bby": "BBY"}           # S3
CONC_SHARES = {"05pct": 0.05, "10pct": 0.10, "20pct": 0.20}   # S2
SECTOR_X2 = "Consumer Discretionary"                # S4
SCALED = ["notional_usd", "notional_signed_usd", "mv_usd", "pnl_usd"]


def fallen_angel(universe, positions, pd_table):
    held = set(positions.issuer_id)
    names = sorted(universe[(universe.rating_final == "BBB-") & universe.issuer_id.isin(held)]
                   .issuer_id)
    out = universe.copy()
    hit = out.issuer_id.isin(names)
    out.loc[hit, "rating_final"] = FALLEN_TO
    out.loc[hit, "rating_band"] = FALLEN_TO.rstrip("+-")
    out.loc[hit, "rating_class"] = "HY"
    out.loc[hit, "rw_sa"] = risk_weight(FALLEN_TO)
    out.loc[hit, "pd_1y"] = float(pd_table.loc[FALLEN_TO, "pd_1y_floored"])
    touched = positions[positions.issuer_id.isin(names)]
    return out, names, touched


def scale_bonds(positions, factors):
    """factors: Series indexed by position_id, applied to bond rows only."""
    out = positions.copy()
    f = out.position_id.map(factors).fillna(1.0)
    for column in SCALED:
        out[column] = out[column] * f
    return out


def single_name(positions, issuer, share):
    bonds = positions[positions.instrument == "BOND"]
    total = bonds.notional_usd.sum()
    target = bonds[bonds.issuer_id == issuer]
    if len(target) != 1:
        raise ValueError(f"{issuer}: expected exactly one bond in the book")
    n = float(target.notional_usd.iloc[0])
    a = share * total / n
    b = (1 - share) * total / (total - n)
    factors = pd.Series(np.where(bonds.issuer_id == issuer, a, b), index=bonds.position_id)
    return scale_bonds(positions, factors), a, b


def sector_double(positions, universe, sector):
    bonds = positions[positions.instrument == "BOND"]
    sectors = bonds.issuer_id.map(universe.set_index("issuer_id").sector)
    total, s = bonds.notional_usd.sum(), bonds.notional_usd[sectors == sector].sum()
    c = (total - 2 * s) / (total - s)
    factors = pd.Series(np.where(sectors == sector, 2.0, c), index=bonds.position_id)
    return scale_bonds(positions, factors), s, c, int((sectors == sector).sum())


def check_positions(universe, book, base):
    validate_inputs(universe, book)
    assert np.isclose(book.notional_usd.sum(), base.notional_usd.sum()), "total notional moved"
    cds = base.instrument == "CDS"
    pd.testing.assert_frame_equal(book[cds].reset_index(drop=True),
                                  base[cds].reset_index(drop=True), check_dtype=False)
    bonds = base.instrument == "BOND"
    price_before = base.loc[bonds, "mv_usd"] / base.loc[bonds, "notional_usd"]
    price_after = book.loc[bonds, "mv_usd"] / book.loc[bonds, "notional_usd"]
    assert np.allclose(price_before, price_after), "a bond price changed"


def main():
    universe, positions = load_inputs(DATA)
    pd_table = pd.read_csv(DATA / "pd_table.csv").set_index("rating")
    BOOKS.mkdir(exist_ok=True)
    log = []

    fa, names, touched = fallen_angel(universe, positions, pd_table)
    validate_inputs(fa, positions)
    assert np.allclose(fa.rating_final.map(risk_weight), fa.rw_sa)
    assert len(fa) == len(universe) == 225
    fa.to_csv(BOOKS / "fallen_angel_universe.csv", index=False)
    log.append(("fallen_angel", "universe", ", ".join(names),
                f"{len(names)} issuers BBB- -> {FALLEN_TO}; rw_sa 0.06 -> "
                f"{risk_weight(FALLEN_TO)}; pd_1y 0.0020 -> "
                f"{float(pd_table.loc[FALLEN_TO, 'pd_1y_floored']):.4f}; "
                f"{len(touched)} positions, USD {touched.notional_usd.sum() / 1e6:,.0f}mm long",
                positions.notional_usd.sum()))

    for tag, issuer in CONC_NAMES.items():
        for size, share in CONC_SHARES.items():
            book, a, b = single_name(positions, issuer, share)
            check_positions(universe, book, positions)
            label = f"conc_{tag}_{size}"
            book.to_csv(BOOKS / f"{label}.csv", index=False)
            n = book.loc[(book.issuer_id == issuer) & (book.instrument == "BOND"), "notional_usd"]
            log.append((label, "positions", issuer,
                        f"{issuer} bond USD {n.iloc[0] / 1e6:,.0f}mm (x{a:.2f}); other 99 bonds "
                        f"x{b:.4f} = USD {10 * b:.2f}mm each", book.notional_usd.sum()))

    book, s, c, count = sector_double(positions, universe, SECTOR_X2)
    check_positions(universe, book, positions)
    book.to_csv(BOOKS / "conc_sector_x2.csv", index=False)
    log.append(("conc_sector_x2", "positions", f"{count} {SECTOR_X2} bonds",
                f"sector bonds x2 (USD {s / 1e6:,.0f}mm -> {2 * s / 1e6:,.0f}mm); "
                f"other bonds x{c:.4f}", book.notional_usd.sum()))

    for label, kind, who, what, total in log:
        print(f"{label:<16} {kind:<9} total USD {total / 1e6:,.0f}mm  {what}")


if __name__ == "__main__":
    main()
