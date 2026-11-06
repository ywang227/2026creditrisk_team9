"""Select the ~100-name base book from data/universe.csv (output of build_universe.py).

Rule: the book is a scaled-down copy of the CDX indices themselves.
  1. Candidate pool  = names with elig_bond_book (qualifying bond + estimated equity loadings).
  2. Slot allocation = proportional to the index composition (largest-remainder rounding):
       IG: 60 slots by sector x rating band, shares from all IG-rated index names;
       HY: 40 slots by sector x rating band, shares from all BB/B-rated index names
           (the proposal's HY book holds BB and B bonds; CCC is excluded).
  3. Shortfalls     = a cell with fewer candidates than slots takes all it has; each missing
                      slot goes, in order, to (i) the same sector in the adjacent rating band,
                      (ii) the same band in another sector, (iii) the adjacent band in any
                      sector, always to the cell most under-represented relative to the index.
  4. Within a cell  = rank by liquidity, mirroring how CDX picks constituents:
                      CDS quote TWO_WAY > SINGLE > SHARED_CURVE > NONE, then own equity
                      over parent proxy, then larger bond amount outstanding, then issuer_id.
CDX.NA.IG/HY are equal-weighted (0.8% / 1% per name in cdx_members), so name-count shares
are the index weights.
     Robustness     = the same slots filled by a random draw within each cell, N_SEEDS seeds.

No capital numbers, PDs beyond the rating, or loadings are used in the selection.
Outputs: data/book.csv, data/book_random.csv.
Run after build_universe.py:  python select_book.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).parent / "data"

# ---------------------------------------------------------------- rules (decisions)
N_IG, N_HY = 60, 40
HY_BANDS = ["BB", "B"]
ADJACENT = {"AAA": ["AA"], "AA": ["A", "AAA"], "A": ["BBB", "AA"], "BBB": ["A"],
            "BB": ["B"], "B": ["BB"]}
QUOTE_RANK = {"TWO_WAY": 0, "SINGLE": 1, "SHARED_CURVE": 2, "NONE": 3}
EQUITY_RANK = {"own": 0, "proxy": 1}
# financials CDS block (sold protection): banks and insurers, chosen in the 10/21 prep doc
FIN_BLOCK = ["AIG", "PRU", "MET", "ALL", "LNC", "RDN", "ALLY", "AXP", "PNC", "COF"]
N_SEEDS = 20


def largest_remainder(shares, n):
    raw = shares * n
    k = np.floor(raw).astype(int)
    k[(raw - k).sort_values(ascending=False).index[: n - k.sum()]] += 1
    return k


def allocate(pop, pool, n):
    """Slots per (sector, band): proportional to pop, capped by pool, shortfalls reassigned."""
    cells = pop.groupby(["sector", "rating_band"]).size()
    target = largest_remainder(cells / cells.sum(), n)
    cap = pool.groupby(["sector", "rating_band"]).size()
    idx = target.index.union(cap.index)
    cells, target, cap = (s.reindex(idx, fill_value=0) for s in (cells, target, cap))
    slots = np.minimum(target, cap)
    deficit = target - slots                                  # missing slots per cell
    log = []
    has_spare = lambda c: slots[c] < cap[c]
    # most under-represented vs the index: largest index count per slot already given
    pick = lambda cs: max(cs, key=lambda c: (cells[c] / (slots[c] + 1), c))
    for (sec, band), k in deficit[deficit > 0].items():
        for _ in range(int(k)):
            # 1) same sector, adjacent band  2) same band, other sector  3) adjacent band, any sector
            tiers = [[(sec, b) for b in ADJACENT.get(band, []) if (sec, b) in idx],
                     [c for c in idx if c[1] == band],
                     [c for c in idx if c[1] in ADJACENT.get(band, [])]]
            for tier in tiers:
                spare = [c for c in tier if has_spare(c)]
                if spare:
                    best = pick(spare)
                    slots[best] += 1
                    log.append(f"{sec}/{band} slot -> {best[0]}/{best[1]}")
                    break
            else:
                raise ValueError("pool too small to fill the book")
    return slots[slots > 0], log


def liquidity_key(df):
    return df.assign(_q=df.cds_quote_type.map(QUOTE_RANK).fillna(9),
                     _e=df.equity_kind.map(EQUITY_RANK).fillna(9)
                     ).sort_values(["_q", "_e", "amt_outstanding", "issuer_id"],
                                   ascending=[True, True, False, True]).drop(columns=["_q", "_e"])


def fill(slots, pool, rng=None):
    picks = []
    for (sec, band), k in slots.items():
        cell = pool[(pool.sector == sec) & (pool.rating_band == band)]
        cell = cell.sample(frac=1, random_state=rng) if rng is not None else liquidity_key(cell)
        picks.append(cell.head(int(k)))
    return pd.concat(picks)


# ---------------------------------------------------------------- load
U = pd.read_csv(DATA / "universe.csv")
U = U.merge(pd.read_csv(DATA / "bonds.csv")[["issuer_id", "amt_outstanding"]], on="issuer_id", how="left")
pool = U[U.elig_bond_book]

ig_pop, ig_pool = U[U.rating_class == "IG"], pool[pool.rating_class == "IG"]
hy_pop = U[(U.rating_class == "HY") & U.rating_band.isin(HY_BANDS)]
hy_pool = pool[(pool.rating_class == "HY") & pool.rating_band.isin(HY_BANDS)]

ig_slots, ig_log = allocate(ig_pop, ig_pool, N_IG)
hy_slots, hy_log = allocate(hy_pop, hy_pool, N_HY)

missing = set(FIN_BLOCK) - set(pool.issuer_id)
if missing:
    raise ValueError(f"financials block names not eligible: {missing}")

# ---------------------------------------------------------------- base selection
book = pd.concat([fill(ig_slots, ig_pool).assign(block="IG bond book"),
                  fill(hy_slots, hy_pool).assign(block="HY bond book")])
book["in_fin_cds_block"] = book.issuer_id.isin(FIN_BLOCK)
book["basis_candidate"] = book.elig_basis_pkg
fin_extra = pool[pool.issuer_id.isin(FIN_BLOCK) & ~pool.issuer_id.isin(book.issuer_id)]
fin_extra = fin_extra.assign(block="Financials CDS block only", in_fin_cds_block=True,
                             basis_candidate=fin_extra.elig_basis_pkg)
book = pd.concat([book, fin_extra])
keep = ["issuer_id", "issuer_name", "index", "block", "sector", "rating_final", "rating_band",
        "rw_sa", "pd_1y", "cds_quote_type", "equity_kind", "amt_outstanding",
        "in_fin_cds_block", "basis_candidate"]
book[keep].to_csv(DATA / "book.csv", index=False)

# ---------------------------------------------------------------- random robustness books
rows = []
for s in range(1, N_SEEDS + 1):
    rng = np.random.RandomState(s)
    b = pd.concat([fill(ig_slots, ig_pool, rng), fill(hy_slots, hy_pool, rng)])
    rows.append(pd.DataFrame({"seed": s, "issuer_id": b.issuer_id, "rating_class": b.rating_class}))
rand = pd.concat(rows)
rand.to_csv(DATA / "book_random.csv", index=False)

# ---------------------------------------------------------------- summary
base = book[book.block != "Financials CDS block only"]
print(f"base book: {len(base)} names (IG {(base.block == 'IG bond book').sum()}, "
      f"HY {(base.block == 'HY bond book').sum()}); financials block adds {len(fin_extra)}")
for name, pop, sel in [("IG", ig_pop, base[base.block == "IG bond book"]),
                       ("HY", hy_pop, base[base.block == "HY bond book"])]:
    for dim in ["sector", "rating_band"]:
        t = pd.DataFrame({"index_share": pop[dim].value_counts(normalize=True),
                          "book_share": sel[dim].value_counts(normalize=True)}).fillna(0)
        print(f"\n{name} by {dim}:\n{(t * 100).round(1).sort_values('index_share', ascending=False)}")
print("\nshortfall reassignments:", ig_log + hy_log or "none")
print("BBB- names in book:", (base.rating_final == "BBB-").sum())
print("basis candidates in book (TWO_WAY CDS):", base.basis_candidate.sum())
print("quote types:", base.cds_quote_type.value_counts().to_dict())
overlap = rand.groupby("seed").issuer_id.apply(lambda s: s.isin(base.issuer_id).mean())
print(f"random books: overlap with base book {overlap.min():.0%}-{overlap.max():.0%}")
