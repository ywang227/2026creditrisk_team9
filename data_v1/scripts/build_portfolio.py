"""Build the shared position file data/portfolio.csv from data/book.csv.

One row per position. All three engines (SA, Gaussian copula, Student-t copula) read this
file and data/universe.csv only.

Decisions (constants below):
  - Every position has the same notional, N = NOTIONAL. CDX.NA.IG / HY are equal-weighted,
    and the Vasicek validation assumes equal exposures. Capital in all three methods scales
    linearly with notional, so the level is a unit, not a result.
  - IG and HY bond book: long the issuer's selected bond (bonds.csv), notional N.
  - Financials CDS block (FIN_BLOCK in select_book.py): sell 5Y protection, notional N each
    (EBA 2013 portfolio 21 design).
  - CDS-bond basis packages: buy 5Y protection, notional N, on N_BASIS issuers already held
    in the bond book, so each package = that bond + bought protection on the same senior
    obligor (MAR22.19 netting). Chosen by a fixed rule: TWO_WAY CDS quote, not in the
    financials block, split IG / HY in the book's 60/40 ratio, largest bond amount
    outstanding first (EBA 2013 portfolio 26 uses 5 names).
  - Direction follows MAR22.10: LONG = loses on default (bond held, protection sold),
    SHORT = gains on default (protection bought). notional_signed > 0 for LONG.
  - P&L = MV - notional for bonds (MAR22.14), with MV = clean price x notional / 100.
    CDS P&L = mark-to-market value to the holder, from a flat-hazard model:
      lambda = s / (1 - R), RPV01 = sum_k dt_k exp(-(r + lambda) t_k), quarterly to maturity,
      value to protection buyer = (s - c) RPV01 N, seller = minus that.
Run after select_book.py:  python build_portfolio.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).parent / "data"

# ---------------------------------------------------------------- rules (decisions)
VAL_DATE = pd.Timestamp("2026-10-14")
NOTIONAL = 10_000_000          # USD per position
CDS_MATURITY = pd.Timestamp("2031-12-20")   # standard 5Y CDS on the valuation date (= CDX series 47)
RISK_FREE = 0.05               # 5Y US Treasury par yield on 2026-10-14 (config/base.yaml)
CDS_RECOVERY = 0.40            # flat-hazard valuation recovery (proposal R = 40%)
N_BASIS = 5
LGD_SA = {"SENIOR": 0.75}      # MAR22.12

# ---------------------------------------------------------------- load
book = pd.read_csv(DATA / "book.csv")
U = pd.read_csv(DATA / "universe.csv").set_index("issuer_id")
bonds = pd.read_csv(DATA / "bonds.csv").set_index("issuer_id")
cds = pd.read_csv(DATA / "cds.csv")
cds = cds[cds.type == "SINGLE"].set_index("id")


def rpv01(spread_bp, maturity=CDS_MATURITY):
    lam = spread_bp / 1e4 / (1 - CDS_RECOVERY)
    # quarterly IMM payment dates (20 Mar/Jun/Sep/Dec) after the valuation date, up to maturity
    dates = [maturity - pd.DateOffset(months=3 * k) for k in range(40)]
    dates = sorted(d for d in dates if d > VAL_DATE)
    t = np.array([(d - VAL_DATE).days for d in dates]) / 365.0
    dt = np.diff(np.concatenate([[0.0], t]))
    return float((dt * np.exp(-(RISK_FREE + lam) * t)).sum())


rows = []


def add(block, iid, instrument, side):
    u = U.loc[iid]
    r = {"block": block, "issuer_id": iid, "issuer_name": u.issuer_name, "index": u["index"],
         "sector": u.sector, "rating_final": u.rating_final, "rating_class": u.rating_class,
         "rw_sa": u.rw_sa, "pd_1y": u.pd_1y, "instrument": instrument, "side": side,
         "notional_usd": NOTIONAL}
    if instrument == "BOND":
        b = bonds.loc[iid]
        r.update(direction="LONG", seniority=b.seniority, isin=b.isin, coupon_pct=b.coupon,
                 maturity=b.maturity, price_clean=b.price_clean, accrued=b.accrued,
                 mv_usd=b.price_clean / 100 * NOTIONAL)
        r["pnl_usd"] = r["mv_usd"] - NOTIONAL
    else:
        c = cds.loc[iid]
        s, cpn = float(c.quote_5y_mid), float(c.coupon_bp)
        a = rpv01(s)
        buyer_value = (s - cpn) / 1e4 * a * NOTIONAL
        mv = buyer_value if side == "BUY_PROTECTION" else -buyer_value
        r.update(direction="SHORT" if side == "BUY_PROTECTION" else "LONG", seniority="SENIOR",
                 maturity=str(CDS_MATURITY.date()), cds_spread_bp=s, cds_coupon_bp=cpn,
                 cds_quote_type=c.quote_type, cds_rpv01=a, mv_usd=mv, pnl_usd=mv)
    r["lgd_sa"] = LGD_SA[r["seniority"]]
    r["notional_signed_usd"] = NOTIONAL if r["direction"] == "LONG" else -NOTIONAL
    rows.append(r)


bond_book = book[book.block.isin(["IG bond book", "HY bond book"])]
for _, b in bond_book.iterrows():
    add(b.block, b.issuer_id, "BOND", "LONG_BOND")
for iid in book[book.in_fin_cds_block].issuer_id:
    add("Financials CDS block", iid, "CDS", "SELL_PROTECTION")

# basis packages: fixed rule, no capital numbers used
cand = bond_book[(bond_book.cds_quote_type == "TWO_WAY") & ~bond_book.in_fin_cds_block].copy()
cand["amt"] = cand.issuer_id.map(bonds.amt_outstanding)
n_ig = round(N_BASIS * 0.6)
basis = pd.concat([
    cand[cand.block == "IG bond book"].sort_values(["amt", "issuer_id"], ascending=[False, True]).head(n_ig),
    cand[cand.block == "HY bond book"].sort_values(["amt", "issuer_id"], ascending=[False, True]).head(N_BASIS - n_ig)])
for iid in basis.issuer_id:
    add("CDS-bond basis", iid, "CDS", "BUY_PROTECTION")

P = pd.DataFrame(rows)
P.insert(0, "position_id", [f"P{i:03d}" for i in range(1, len(P) + 1)])
P["basis_package"] = P.issuer_id.isin(basis.issuer_id)
cols = ["position_id", "block", "issuer_id", "issuer_name", "index", "sector", "rating_final",
        "rating_class", "rw_sa", "pd_1y", "instrument", "side", "direction", "seniority", "lgd_sa",
        "notional_usd", "notional_signed_usd", "mv_usd", "pnl_usd", "maturity", "isin", "coupon_pct",
        "price_clean", "accrued", "cds_spread_bp", "cds_coupon_bp", "cds_quote_type", "cds_rpv01",
        "basis_package"]
P[cols].to_csv(DATA / "portfolio.csv", index=False)

# ---------------------------------------------------------------- summary
print(P.groupby(["block", "instrument", "direction"]).agg(n=("position_id", "size"),
      notional_mm=("notional_usd", lambda x: x.sum() / 1e6),
      pnl_mm=("pnl_usd", lambda x: round(x.sum() / 1e6, 2))))
print("issuers:", P.issuer_id.nunique(), "| positions:", len(P),
      "| gross notional $mm:", P.notional_usd.sum() / 1e6)
print("basis packages:", list(basis.issuer_id))
