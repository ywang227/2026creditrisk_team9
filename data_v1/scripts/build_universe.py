"""Build a cleaned issuer universe for the MF772 default-risk-capital project.

Reads the contract CSVs in data/ and writes data/universe.csv with, per issuer:
final rating (worst-of S&P / Moody's), rating class (IG/HY by rating), PD, SA risk
weight, bond / CDS availability, the equity series used, factor loadings a, b and
where they came from, and eligibility flags for each block of the base book.

Every rule is a named constant at the top so the team can change a decision in one place.
Run:  python build_universe.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).parent / "data"

# ---------------------------------------------------------------- rules (decisions)
MIN_WEEKS = 515            # ~9.9 years of weekly returns; MAR33.20(2) asks for 10 years
PE_SPONSORS = {"APO", "TPG", "KKR", "BX", "CG", "ARES"}   # proxies that are financial sponsors
FX_NON_USD = {"BBD/B CN"}  # equity series not in USD: loadings from SECTOR_AVG instead
NEG_B_RULE = "floor0"      # negative sector loadings: "floor0" or "keep"
MAX_SYS_VAR = 0.95         # cap on a^2 + b^2

# Moody's -> S&P notch scale
M2S = {"Aaa": "AAA", "Aa1": "AA+", "Aa2": "AA", "Aa3": "AA-", "A1": "A+", "A2": "A",
       "A3": "A-", "Baa1": "BBB+", "Baa2": "BBB", "Baa3": "BBB-", "Ba1": "BB+",
       "Ba2": "BB", "Ba3": "BB-", "B1": "B+", "B2": "B", "B3": "B-", "Caa1": "CCC+",
       "Caa2": "CCC", "Caa3": "CCC-", "Ca": "CC", "C": "C"}
SCALE = ["AAA", "AA+", "AA", "AA-", "A+", "A", "A-", "BBB+", "BBB", "BBB-", "BB+", "BB",
         "BB-", "B+", "B", "B-", "CCC+", "CCC", "CCC-", "CC", "C"]
RANK = {r: i for i, r in enumerate(SCALE)}
# MAR22.24 Table 2
RW_BAND = {"AAA": 0.005, "AA": 0.02, "A": 0.03, "BBB": 0.06, "BB": 0.15, "B": 0.30, "CCC": 0.50}


def band(notch):
    base = notch.rstrip("+-")
    return "CCC" if base in ("CCC", "CC", "C") else base


def pd_key(notch):
    return "CCC/C" if band(notch) == "CCC" else notch


# ---------------------------------------------------------------- load
iss = pd.read_csv(DATA / "issuers.csv")
bonds = pd.read_csv(DATA / "bonds.csv")
cds = pd.read_csv(DATA / "cds.csv")
pdt = pd.read_csv(DATA / "pd_table.csv").set_index("rating")
eq = pd.read_csv(DATA / "equity_weekly.csv", parse_dates=["date"]).set_index("date")
ret = np.log(eq).diff().iloc[1:]

# ---------------------------------------------------------------- 1. worst-of rating
def final_rating(row):
    sp = row.rating_sp if isinstance(row.rating_sp, str) else None
    md = M2S.get(row.rating_moody) if isinstance(row.rating_moody, str) else None
    cands = [(r, s) for r, s in ((sp, "S&P"), (md, "Moody's")) if r]
    worst = max(cands, key=lambda c: RANK[c[0]])
    src = worst[1] if len(cands) == 1 or sp != md else "both"
    return pd.Series({"rating_final": worst[0], "rating_source": src,
                      "rating_sp_equiv_moody": md})

iss = iss.join(iss.apply(final_rating, axis=1))
iss["rating_band"] = iss.rating_final.map(band)
iss["rw_sa"] = iss.rating_band.map(RW_BAND)
iss["pd_1y"] = iss.rating_final.map(lambda r: pdt.loc[pd_key(r), "pd_1y_floored"])
# 2. rating class by rating, not by index membership
iss["rating_class"] = np.where(iss.rating_final.map(RANK) <= RANK["BBB-"], "IG", "HY")

# ---------------------------------------------------------------- market data flags
iss["has_bond"] = iss.issuer_id.isin(bonds.issuer_id)
q = cds[cds.type == "SINGLE"].set_index("id")
iss["cds_quote_type"] = iss.issuer_id.map(q.quote_type)
iss["cds_mid_bp"] = iss.issuer_id.map(q.quote_5y_mid)

# ---------------------------------------------------------------- 3/5/8. equity series
def equity_series(row):
    if isinstance(row.equity_ticker, str):
        return row.equity_ticker, "own"
    p = row.equity_proxy
    if p == "SECTOR_AVG":
        return None, "sector_avg (no listed parent)"
    if p in PE_SPONSORS:
        return None, f"sector_avg (proxy {p} is a financial sponsor)"
    return p, "proxy"

iss[["equity_series", "equity_kind"]] = iss.apply(lambda r: pd.Series(equity_series(r)), axis=1)
weeks = ret.notna().sum()
iss["equity_weeks"] = iss.equity_series.map(lambda t: int(weeks[t]) if isinstance(t, str) else 0)

# ---------------------------------------------------------------- loadings
def estimate(ticker, etf):
    d = pd.concat([ret[ticker], ret["SPY"], ret[etf]], axis=1, keys=["y", "m", "s"]).dropna()
    g = np.polyfit(d.m, d.s, 1)
    s_res = d.s - (g[0] * d.m + g[1])              # sector return net of market
    X = np.column_stack([np.ones(len(d)), d.m, s_res])
    beta, *_ = np.linalg.lstsq(X, d.y, rcond=None)
    resid = d.y - X @ beta
    se = np.sqrt(np.diag(np.linalg.inv(X.T @ X)) * resid.var(ddof=3))
    a = beta[1] * d.m.std() / d.y.std()
    b = beta[2] * s_res.std() / d.y.std()
    return a, b, beta[2] / se[2], len(d), d.index[0].date()

rows = []
for _, r in iss.iterrows():
    t = r.equity_series
    ok = isinstance(t, str) and t not in FX_NON_USD and r.equity_weeks >= MIN_WEEKS
    if ok:
        a, b, tb, n, start = estimate(t, r.sector_etf)
        rows.append((r.issuer_id, a, b, tb, n, str(start), "estimated"))
    else:
        if not isinstance(t, str):
            why = r.equity_kind
        elif t in FX_NON_USD:
            why = "sector_avg (equity not in USD)"
        else:
            why = f"sector_avg (only {r.equity_weeks} weeks of equity)"
        rows.append((r.issuer_id, np.nan, np.nan, np.nan, 0, "", why))
L = pd.DataFrame(rows, columns=["issuer_id", "a_raw", "b_raw", "t_b", "n_weeks_fit",
                                "fit_start", "loading_source"])
iss = iss.merge(L, on="issuer_id")

# 7. negative sector loadings
iss["b"] = iss.b_raw.clip(lower=0) if NEG_B_RULE == "floor0" else iss.b_raw
iss["a"] = iss.a_raw.clip(lower=0)

# 6. SECTOR_AVG = median (a, b) of estimated names in same sector and rating class,
#    falling back to the sector alone when fewer than 3 peers
est = iss[iss.loading_source == "estimated"]
for i, r in iss[iss.loading_source != "estimated"].iterrows():
    peers = est[(est.sector == r.sector) & (est.rating_class == r.rating_class)]
    level = "sector+class"
    if len(peers) < 3:
        peers, level = est[est.sector == r.sector], "sector"
    iss.loc[i, ["a", "b"]] = peers[["a", "b"]].median().values
    iss.loc[i, "loading_source"] += f" -> median of {len(peers)} {level} peers"

# cap a^2 + b^2
sv = iss.a ** 2 + iss.b ** 2
scale = np.sqrt(np.minimum(1, MAX_SYS_VAR / sv))
iss["a"], iss["b"] = iss.a * scale, iss.b * scale
iss["sys_var"] = iss.a ** 2 + iss.b ** 2

# ---------------------------------------------------------------- eligibility for the base book
good_equity = iss.loading_source.eq("estimated")
iss["elig_bond_book"] = iss.has_bond & good_equity
iss["elig_fin_cds_block"] = (iss.sector == "Financials") & good_equity & iss.cds_quote_type.isin(["TWO_WAY", "SINGLE"])
iss["elig_basis_pkg"] = iss.has_bond & good_equity & iss.cds_quote_type.eq("TWO_WAY")
iss["elig_hedge_quote"] = iss.cds_quote_type.eq("TWO_WAY")

def reasons(r):
    out = []
    if not r.has_bond: out.append("no qualifying bond")
    if r.loading_source != "estimated": out.append(r.loading_source.split(" ->")[0])
    return "; ".join(out)
iss["bond_book_exclusion"] = iss.apply(lambda r: "" if r.elig_bond_book else reasons(r), axis=1)

cols = ["issuer_id", "issuer_name", "index", "sector", "sector_etf", "rating_sp", "rating_moody",
        "rating_final", "rating_source", "rating_class", "rating_band", "rw_sa", "pd_1y",
        "has_bond", "cds_quote_type", "cds_mid_bp", "equity_series", "equity_kind", "equity_weeks",
        "fit_start", "n_weeks_fit", "a_raw", "b_raw", "t_b", "a", "b", "sys_var", "loading_source",
        "elig_bond_book", "elig_fin_cds_block", "elig_basis_pkg", "elig_hedge_quote",
        "bond_book_exclusion"]
iss[cols].to_csv(DATA / "universe.csv", index=False)

# ---------------------------------------------------------------- summary
print("rating changed vs S&P-first rating_used:")
bu = bonds.set_index("issuer_id").rating_used
chg = iss[iss.issuer_id.isin(bu.index)]
chg = chg[chg.rating_final != chg.issuer_id.map(bu)]
print(f"  {len(chg)} bond issuers; RW band changed for "
      f"{(chg.rating_band != chg.issuer_id.map(bu).map(band)).sum()}")
print(pd.crosstab(iss["index"], iss.rating_class, rownames=["index"], colnames=["rating class"]))
print("\neligible for bond book by rating class:")
print(iss[iss.elig_bond_book].groupby("rating_class").size())
print(iss[iss.elig_bond_book].groupby(["rating_class", "rating_band"]).size())
print("\nsectors (eligible bond book):", iss[iss.elig_bond_book].sector.nunique())
print(iss[iss.elig_bond_book].pivot_table(index="sector", columns="rating_class", values="issuer_id", aggfunc="count", fill_value=0))
print("\nfinancials CDS block candidates:", iss.elig_fin_cds_block.sum(),
      list(iss[iss.elig_fin_cds_block].issuer_id))
print("basis package candidates:", iss.elig_basis_pkg.sum())
print("\nloading sources:\n", iss.loading_source.str.split(" ->").str[0].value_counts())
neg = iss[iss.b_raw < 0]
print(f"\nnegative b: {len(neg)}, |t| > 2: {(neg.t_b.abs() > 2).sum()}")
print(neg[["issuer_id", "sector", "b_raw", "t_b"]].round(3).to_string(index=False))
print("\nmedian sys_var by class:\n", iss.groupby("rating_class").sys_var.median().round(3))
