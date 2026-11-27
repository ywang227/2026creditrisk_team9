"""Build the rating-neutral concentration books (professor's suggestion, meeting of Nov 2026).

Writes, into part_c_t/extra_books/:
    conc_len_20pct_bbbfund.csv   Lennar (BBB) bond at 20% of bond notional
    conc_bby_20pct_bbbfund.csv   Best Buy (BBB+) bond at 20% of bond notional

Why: the published books conc_len_20pct and conc_bby_20pct (books/build_books.py,
standard S2-S3) fund the concentrated name pro rata from all 99 other bonds, HY
included. That moves two things at once: the book gets more concentrated, and
its average rating improves (average bond RW 11.2% -> 10.2%, average PD 0.61% ->
0.51%), which is why the standardised charge falls. Here the extra notional is
taken only from the other bonds with the same SA risk weight as the target (the
BBB band, RW 6%), so the rating mix, average RW and average PD of the bond book
stay where they were and only concentration changes.

Rules:
- The target bond goes to SHARE x total bond notional (USD 1,000mm), as in S2.
- Funding: every other bond whose rw_sa equals the target's, except bonds of
  basis-package issuers (VZ), whose CDS leg would otherwise stop netting. They
  are all scaled by one factor, so total notional stays at USD 1,150mm.
- Prices, CDS rows and the universe are unchanged; checked with Pair A's
  check_positions() from books/build_books.py, which is only imported.

Run from the repository root:
    python part_c_t/build_rating_neutral_books.py
Then (Pair C, Student-t; Pairs A and B run --models SA / GAUSS themselves):
    python part_c_t/run_experiments.py --manifest part_c_t/experiments_manifest.csv \\
        --models T
    python part_c_t/paired_intervals.py --labels conc_len_20pct_bbbfund conc_bby_20pct_bbbfund
    python part_c_t/compare_models.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from books.build_books import check_positions, scale_bonds
from core import load_inputs

DATA, OUT = ROOT / "data_v1", ROOT / "part_c_t" / "extra_books"
SHARE = 0.20
TARGETS = {"len": "LEN", "bby": "BBY"}


def band_funded(positions, issuer, share=SHARE):
    """The target bond at `share` of bond notional, funded by bonds with its risk weight.

    Returns the book, the target's scale factor, the funding factor and the
    number of funding bonds.
    """
    bonds = positions[positions.instrument == "BOND"]
    total = bonds.notional_usd.sum()
    target = bonds[bonds.issuer_id == issuer]
    if len(target) != 1:
        raise ValueError(f"{issuer}: expected exactly one bond in the book")
    basis = set(positions.loc[positions.basis_package, "issuer_id"])
    rw = float(target.rw_sa.iloc[0])
    funders = bonds[(bonds.issuer_id != issuer) & np.isclose(bonds.rw_sa, rw)
                    & ~bonds.issuer_id.isin(basis)]
    n_target, n_fund = float(target.notional_usd.iloc[0]), funders.notional_usd.sum()
    added = share * total - n_target
    if added >= n_fund:
        raise ValueError(f"{issuer}: bonds at RW {rw:.0%} hold only USD {n_fund / 1e6:,.0f}mm, "
                         f"too little to fund USD {added / 1e6:,.0f}mm")
    a, b = share * total / n_target, (n_fund - added) / n_fund
    factors = pd.concat([pd.Series(a, index=target.position_id),
                         pd.Series(b, index=funders.position_id)])
    return scale_bonds(positions, factors), a, b, len(funders)


def bond_mix(book):
    """Notional-weighted average SA risk weight and PD of the bond book."""
    bonds = book[book.instrument == "BOND"]
    weights = bonds.notional_usd / bonds.notional_usd.sum()
    return float((weights * bonds.rw_sa).sum()), float((weights * bonds.pd_1y).sum())


def main():
    universe, positions = load_inputs(DATA)
    OUT.mkdir(exist_ok=True)
    base_rw, base_pd = bond_mix(positions)
    for tag, issuer in TARGETS.items():
        book, a, b, count = band_funded(positions, issuer)
        check_positions(universe, book, positions)
        rw, pd_ = bond_mix(book)
        assert np.isclose(rw, base_rw), "average risk weight moved"
        label = f"conc_{tag}_{int(SHARE * 100)}pct_bbbfund"
        book.to_csv(OUT / f"{label}.csv", index=False)
        print(f"{label}: {issuer} x{a:.0f} (USD {SHARE * 1e3:,.0f}mm); {count} other bonds at "
              f"the same RW x{b:.4f}; total USD {book.notional_usd.sum() / 1e6:,.0f}mm; "
              f"avg bond RW {rw:.2%} (base {base_rw:.2%}), avg PD {pd_:.3%} (base {base_pd:.3%})")


if __name__ == "__main__":
    main()
