"""Basel MAR22 standardised default risk charge (Part A).

Read in order: position JTD -> maturity scaling -> obligor netting ->
hedge benefit ratio -> weighted charge -> attribution.

Scope, matching the book: non-securitisations only, every issuer in the
corporates bucket (MAR22.22), so the total charge is that one bucket's charge.
Index hedges enter already split into one CDS row per constituent
(decompose_index), which is also what the copula engine needs.

    JTD_long  = max(LGD * N + P&L, 0)          N signed: > 0 long, < 0 short
    JTD_short = min(LGD * N + P&L, 0)          (MAR22.13-22.14)
    scaled JTD = JTD * min(max(maturity in years, 0.25), 1)   (MAR22.16-22.17)
    net JTD_i  = sum of scaled JTDs of obligor i                 (MAR22.18-22.20)
    HBR = sum net long / (sum net long + sum |net short|)        (MAR22.23)
    K_SA = max(sum RW_i net long_i - HBR * sum RW_i |net short_i|, 0)  (MAR22.24)
"""
from datetime import datetime, timezone

import numpy as np
import pandas as pd

VALUATION_DATE = pd.Timestamp("2026-10-14")
MATURITY_FLOOR_YEARS = 0.25
LGD_BY_SENIORITY = {"SENIOR": 0.75, "SUBORDINATED": 1.00}   # MAR22.12
RW_BY_BAND = {"AAA": 0.005, "AA": 0.02, "A": 0.03, "BBB": 0.06,    # MAR22.24 Table 2
              "BB": 0.15, "B": 0.30, "CCC": 0.50}


def rating_band(notch):
    """'BBB-' -> 'BBB'; CCC, CC and C share one band."""
    base = str(notch).rstrip("+-")
    return "CCC" if base in ("CCC", "CC", "C") else base


def risk_weight(notch):
    return RW_BY_BAND[rating_band(notch)]


def maturity_weight(maturity, valuation_date=VALUATION_DATE):
    """Fraction of a year to maturity, floored at three months and capped at one."""
    years = (pd.DatetimeIndex(pd.to_datetime(maturity)) - valuation_date).days / 365.0
    return np.clip(np.asarray(years, dtype=float), MATURITY_FLOOR_YEARS, 1.0)


def position_jtd(positions, valuation_date=VALUATION_DATE):
    """Per-position gross and maturity-scaled JTD; does not modify the input."""
    out = positions.copy()
    if "lgd_sa" not in out:
        out["lgd_sa"] = out.seniority.str.upper().map(LGD_BY_SENIORITY)
    if out.lgd_sa.isna().any():
        raise ValueError("Every position needs an SA LGD (seniority SENIOR or SUBORDINATED)")
    raw = out.lgd_sa * out.notional_signed_usd + out.pnl_usd
    long = out.direction.eq("LONG")
    out["jtd_usd"] = np.where(long, np.maximum(raw, 0.0), np.minimum(raw, 0.0))
    if "maturity_years" in out:   # explicit years, e.g. the hand-worked example
        out["maturity_weight"] = np.clip(out.maturity_years.astype(float),
                                         MATURITY_FLOOR_YEARS, 1.0)
    elif "maturity" in out and out.maturity.notna().all():
        out["maturity_weight"] = maturity_weight(out.maturity, valuation_date)
    else:
        out["maturity_weight"] = 1.0
    out["jtd_scaled_usd"] = out.jtd_usd * out.maturity_weight
    return out


def check_offsetting(jtd):
    """MAR22.19: a short offsets a long only if it is of the same or lower seniority.

    The v1 book and CDX constituents are senior or subordinated. A subordinated
    short against a senior long is allowed; a senior short against only a
    subordinated long is not, and is refused rather than netted silently.
    """
    # higher LGD = lower seniority
    for issuer, g in jtd.groupby("issuer_id"):
        longs, shorts = g[g.direction == "LONG"], g[g.direction == "SHORT"]
        if len(longs) and len(shorts) and shorts.lgd_sa.min() < longs.lgd_sa.min():
            raise ValueError(f"{issuer}: short is senior to every long; netting not allowed")


def standardised_charge(universe, positions, scenario="base", valuation_date=VALUATION_DATE):
    """K_SA with issuer, block and position attribution.

    Issuer contribution: RW * net JTD for a net long, HBR * RW * net JTD (negative)
    for a net short, so contributions add up to the charge before its zero floor.
    A position's share of its issuer's contribution is proportional to its scaled JTD.
    """
    jtd = position_jtd(positions, valuation_date)
    check_offsetting(jtd)
    rw = universe.set_index("issuer_id").rw_sa
    issuers = (jtd.groupby("issuer_id", as_index=False)
               .agg(jtd_long_usd=("jtd_scaled_usd", lambda s: s[s > 0].sum()),
                    jtd_short_usd=("jtd_scaled_usd", lambda s: s[s < 0].sum()),
                    net_jtd_usd=("jtd_scaled_usd", "sum")))
    issuers["rw_sa"] = issuers.issuer_id.map(rw)
    if issuers.rw_sa.isna().any():
        raise ValueError("Missing SA risk weight for some issuers")
    net_long = issuers.net_jtd_usd.clip(lower=0)
    net_short = issuers.net_jtd_usd.clip(upper=0)
    denominator = net_long.sum() + (-net_short).sum()
    hbr = net_long.sum() / denominator if denominator > 0 else 0.0
    weighted_long = float((issuers.rw_sa * net_long).sum())
    weighted_short = float((issuers.rw_sa * -net_short).sum())
    charge_pre_floor = weighted_long - hbr * weighted_short
    capital = max(charge_pre_floor, 0.0)

    issuers["side"] = np.where(issuers.net_jtd_usd > 0, "NET_LONG",
                               np.where(issuers.net_jtd_usd < 0, "NET_SHORT", "FLAT"))
    factor = np.where(issuers.net_jtd_usd > 0, 1.0, hbr)
    issuers["contribution_usd"] = factor * issuers.rw_sa * issuers.net_jtd_usd
    issuers = universe[["issuer_id", "sector", "rating_final"]].merge(issuers, on="issuer_id")

    jtd["issuer_factor"] = jtd.issuer_id.map(issuers.set_index("issuer_id").net_jtd_usd.gt(0)
                                             .map({True: 1.0, False: hbr}))
    jtd["contribution_usd"] = jtd.issuer_factor * jtd.issuer_id.map(rw) * jtd.jtd_scaled_usd
    blocks = jtd.groupby("block", as_index=False).agg(
        notional_usd=("notional_usd", "sum"), jtd_scaled_usd=("jtd_scaled_usd", "sum"),
        contribution_usd=("contribution_usd", "sum"))

    summary = {"model": "SA", "scenario": scenario, "capital_usd": capital,
               "var_usd": np.nan, "es_usd": np.nan, "recovery": np.nan, "confidence": np.nan,
               "n_sims": np.nan, "seed": np.nan, "n_bootstrap": np.nan, "nu": np.nan,
               "mean_loss_usd": np.nan, "target_mean_loss_usd": np.nan,
               "ci_lo_usd": np.nan, "ci_hi_usd": np.nan,
               "es_ci_lo_usd": np.nan, "es_ci_hi_usd": np.nan,
               "run_utc": datetime.now(timezone.utc).isoformat(),
               "positions_source": "",
               "hbr": hbr, "net_long_jtd_usd": float(net_long.sum()),
               "net_short_jtd_usd": float(net_short.sum()),
               "rw_net_long_usd": weighted_long, "rw_net_short_usd": weighted_short,
               "charge_pre_floor_usd": charge_pre_floor,
               "n_positions": len(jtd), "n_issuers": len(issuers)}
    return {"summary": summary, "issuers": issuers.sort_values("issuer_id").reset_index(drop=True),
            "blocks": blocks, "positions": jtd}


def decompose_index(members, universe, index, notional_usd, side, pnl_usd=0.0,
                    maturity="2031-12-20", block="Index hedge", id_prefix="IDX"):
    """Split a CDX trade into one single-name CDS row per constituent (MAR22.21).

    members: data_v1/cdx_members.csv. Constituent notional = weight * notional;
    the index mark-to-market is allocated pro rata to weight. side is
    BUY_PROTECTION (SHORT) or SELL_PROTECTION (LONG).
    """
    m = members[members["index"] == index].copy()
    name_to_id = universe.set_index("issuer_name").issuer_id
    m["issuer_id"] = m.member_name.map(name_to_id)
    if m.issuer_id.isna().any():
        raise ValueError(f"Unmatched constituents: {list(m[m.issuer_id.isna()].member_name)}")
    w = m.weight_pct / 100.0
    if not np.isclose(w.sum(), 1.0):
        raise ValueError("Index weights must sum to 100%")
    direction = "SHORT" if side == "BUY_PROTECTION" else "LONG"
    sign = -1.0 if direction == "SHORT" else 1.0
    seniority = m.seniority.str.upper()
    rows = pd.DataFrame({
        "position_id": [f"{id_prefix}{index}{i:03d}" for i in range(1, len(m) + 1)],
        "block": block, "issuer_id": m.issuer_id.to_numpy(), "instrument": "CDS",
        "side": side, "direction": direction, "seniority": seniority.to_numpy(),
        "notional_usd": (w * notional_usd).to_numpy(),
        "notional_signed_usd": (sign * w * notional_usd).to_numpy(),
        "pnl_usd": (w * pnl_usd).to_numpy(), "maturity": maturity})
    rows["lgd_sa"] = rows.seniority.map(LGD_BY_SENIORITY)
    return rows
