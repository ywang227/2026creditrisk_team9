"""Build the week-4 hedge books (Stress Test and Hedging Standard v2.0, part 3).

Writes, next to this file, for each package ID:
    <ID>.csv          the hedged book: the 115 base rows unchanged plus the hedge rows (section 3.1)
    <ID>_rows.csv     the hedge rows alone, for part_c_t/run_experiments.py --add-positions
Packages: hedge_a, hedge_a_sa, hedge_b, hedge_c at equal notional, and hedge_b_eqcost,
hedge_c_eqcost resized to the annual cost of hedge_a (section 3.3). Also writes
hedge_costs.csv (section 3.4) and top_five_overlap.csv (section 3.2).

Every hedge is bought 5Y protection maturing 2031-12-20. Hedge rows carry the base-book CDS
mark (H5): (s - c) / 10,000 x RPV01(s) x N for single names; CDX IG the same with s = 60.41 bp,
c = 100 bp; CDX HY (100 - P) / 100 x N on its quoted price P.

Run from the repository root:  python books/build_hedges.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import decompose_index, load_inputs, validate_inputs

DATA, BOOKS = ROOT / "data_v1", ROOT / "books"
MM = 1e6

# ---------------------------------------------------------------- rules (standard v2.0)
VAL_DATE = pd.Timestamp("2026-10-14")
CDS_MATURITY = pd.Timestamp("2031-12-20")
RISK_FREE, CDS_RECOVERY = 0.05, 0.40
PACKAGES = {                                             # section 3.1, sizes from H4
    "hedge_a": [("RIG", 10), ("SVC", 10), ("MGM", 10), ("ALLY", 20), ("CZR", 10)],
    "hedge_a_sa": [("RIG", 10), ("NBR", 10), ("NCLH", 10), ("CLF", 10), ("NWL", 10)],
    "hedge_b": [("VENLNG", 10), ("HOUS", 10), ("CVNA", 10), ("HST", 20), ("KSS", 10)],
}
PROXY_OF = {"RIG": "VENLNG", "SVC": "HOUS", "MGM": "CVNA", "ALLY": "HST", "CZR": "KSS"}
INDEX_LEGS = {"IG": 40.4 * MM, "HY": 19.6 * MM}           # H3
SCALED = ["notional_usd", "notional_signed_usd", "mv_usd", "pnl_usd"]
BOND_COLUMNS = ["isin", "coupon_pct", "price_clean", "accrued"]


def rpv01(spread_bp, maturity=CDS_MATURITY):
    """Copied from data_v1/scripts/build_portfolio.py (importing it reruns the build)."""
    lam = spread_bp / 1e4 / (1 - CDS_RECOVERY)
    dates = [maturity - pd.DateOffset(months=3 * k) for k in range(40)]
    dates = sorted(d for d in dates if d > VAL_DATE)
    t = np.array([(d - VAL_DATE).days for d in dates]) / 365.0
    dt = np.diff(np.concatenate([[0.0], t]))
    return float((dt * np.exp(-(RISK_FREE + lam) * t)).sum())


def hy_spread_from_price(price, coupon_bp=500.0):
    """Spread s with (s - c)/10,000 x RPV01(s) = (100 - P)/100 (section 3.4)."""
    return brentq(lambda s: (s - coupon_bp) / 1e4 * rpv01(s) - (100 - price) / 100, 1, 5000)


def single_name_rows(package, universe, cds, columns):
    u = universe.set_index("issuer_id")
    rows = []
    for k, (issuer, size) in enumerate(package, 1):
        n = size * MM
        q = cds.loc[issuer]
        s, c = float(q.quote_5y_mid), float(q.coupon_bp)
        a = rpv01(s)
        mark = (s - c) / 1e4 * a * n
        rows.append({
            "position_id": f"H{k:03d}", "block": "Hedge", "issuer_id": issuer,
            "issuer_name": u.loc[issuer, "issuer_name"], "index": u.loc[issuer, "index"],
            "sector": u.loc[issuer, "sector"], "rating_final": u.loc[issuer, "rating_final"],
            "rating_class": u.loc[issuer, "rating_class"], "rw_sa": u.loc[issuer, "rw_sa"],
            "pd_1y": u.loc[issuer, "pd_1y"], "instrument": "CDS", "side": "BUY_PROTECTION",
            "direction": "SHORT", "seniority": "SENIOR", "lgd_sa": 0.75,
            "notional_usd": n, "notional_signed_usd": -n, "mv_usd": mark, "pnl_usd": mark,
            "maturity": str(CDS_MATURITY.date()), "cds_spread_bp": s, "cds_coupon_bp": c,
            "cds_quote_type": q.quote_type, "cds_rpv01": a, "basis_package": False})
    return pd.DataFrame(rows).reindex(columns=columns)


def index_rows(universe, members, index_quotes, columns):
    ig, hy = index_quotes.loc["CDX_IG"], index_quotes.loc["CDX_HY"]
    marks = {
        "IG": (float(ig.quote_5y_mid) - float(ig.coupon_bp)) / 1e4
              * rpv01(float(ig.quote_5y_mid)) * INDEX_LEGS["IG"],
        "HY": (100 - float(hy.quote_5y_mid)) / 100 * INDEX_LEGS["HY"],
    }
    parts = [decompose_index(members, universe, ix, INDEX_LEGS[ix], "BUY_PROTECTION",
                             pnl_usd=marks[ix], maturity=str(CDS_MATURITY.date()))
             for ix in ["IG", "HY"]]
    rows = pd.concat(parts, ignore_index=True)
    rows["mv_usd"] = rows.pnl_usd
    rows["basis_package"] = False
    return rows.reindex(columns=columns), marks


def scale(rows, k):
    out = rows.copy()
    for column in SCALED:
        out[column] = out[column] * k
    return out


def main():
    universe, base = load_inputs(DATA)
    cds_all = pd.read_csv(DATA / "inputs" / "cds.csv").set_index("id")
    cds = cds_all[cds_all.type == "SINGLE"]
    index_quotes = cds_all[cds_all.type == "INDEX"]
    members = pd.read_csv(DATA / "cdx_members.csv")
    columns = list(base.columns)

    # base-book marks must reproduce with the copied rpv01, or the hedge marks are not comparable
    sample = base[base.instrument == "CDS"]
    check = [(s - c) / 1e4 * rpv01(s) * n * (1 if d == "SHORT" else -1)
             for s, c, n, d in zip(sample.cds_spread_bp, sample.cds_coupon_bp,
                                   sample.notional_usd, sample.direction)]
    assert np.allclose(check, sample.pnl_usd, atol=1e-6), "rpv01 does not reproduce base marks"

    packages = {name: single_name_rows(legs, universe, cds, columns)
                for name, legs in PACKAGES.items()}
    packages["hedge_c"], index_marks = index_rows(universe, members, index_quotes, columns)

    # ---------------- costs (section 3.4)
    hy_spread = hy_spread_from_price(float(index_quotes.loc["CDX_HY", "quote_5y_mid"]))
    cost_rows = []
    for name, legs in PACKAGES.items():
        for issuer, size in legs:
            q = cds.loc[issuer]
            cost_rows.append((name, issuer, size * MM, float(q.quote_5y_mid), q.quote_type))
    for ix, s in [("IG", float(index_quotes.loc["CDX_IG", "quote_5y_mid"])), ("HY", hy_spread)]:
        cost_rows.append(("hedge_c", f"CDX_{ix}", INDEX_LEGS[ix], s,
                          index_quotes.loc[f"CDX_{ix}", "quote_type"]))
    costs = pd.DataFrame(cost_rows, columns=["package", "issuer_id", "notional_usd",
                                             "spread_bp", "quote_type"])
    costs["annual_cost_usd"] = costs.spread_bp / 1e4 * costs.notional_usd
    total = costs.groupby("package").annual_cost_usd.sum()

    # ---------------- equal cost (section 3.3)
    for name in ["hedge_b", "hedge_c"]:
        k = total["hedge_a"] / total[name]
        packages[f"{name}_eqcost"] = scale(packages[name], k)
        legs = costs[costs.package == name].copy()
        legs["package"] = f"{name}_eqcost"
        legs[["notional_usd", "annual_cost_usd"]] *= k
        costs = pd.concat([costs, legs], ignore_index=True)
    total = costs.groupby("package").annual_cost_usd.sum()
    costs.to_csv(BOOKS / "hedge_costs.csv", index=False)

    # ---------------- write the books
    for name, rows in packages.items():
        book = pd.concat([base, rows], ignore_index=True)
        validate_inputs(universe, book)
        assert book.position_id.is_unique
        pd.testing.assert_frame_equal(book.iloc[:len(base)], base, check_dtype=False)
        rows.to_csv(BOOKS / f"{name}_rows.csv", index=False)
        book.to_csv(BOOKS / f"{name}.csv", index=False)
        print(f"{name:<16} {len(rows):>3} hedge rows  notional USD {rows.notional_usd.sum() / MM:7.2f}mm"
              f"  mark USD {rows.pnl_usd.sum() / MM:+7.3f}mm  cost USD {total[name] / MM:.3f}mm/yr")

    # ---------------- top-five overlap (section 3.2)
    res = ROOT / "results"
    top = lambda f, col: (pd.read_csv(res / f).sort_values(col, ascending=False)
                          .issuer_id.head(5).tolist())
    overlap = pd.DataFrame({
        "rank": range(1, 6),
        "gauss_incremental_var": top("results_GAUSS_base_issuers.csv", "incremental_var_usd"),
        "sa_contribution": top("results_SA_base_issuers.csv", "contribution_usd"),
        "t_incremental_var": top("results_T_base_issuers.csv", "incremental_var_usd"),
    })
    overlap["proxy_of_gauss_target"] = overlap.gauss_incremental_var.map(PROXY_OF)
    overlap.to_csv(BOOKS / "top_five_overlap.csv", index=False)

    print(f"\nCDX HY spread from price: {hy_spread:.1f} bp; index marks IG "
          f"{index_marks['IG'] / MM:+.3f}mm, HY {index_marks['HY'] / MM:+.3f}mm")
    print(overlap.to_string(index=False))


if __name__ == "__main__":
    main()
