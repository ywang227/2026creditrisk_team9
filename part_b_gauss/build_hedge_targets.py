"""Publish the matching hedge targets from the reference Gaussian base run.

Run from the repository root: python part_b_gauss/build_hedge_targets.py
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    results = ROOT / "results"
    summary = pd.read_csv(results / "results_GAUSS_base.csv")
    reference_settings = {
        "model": "GAUSS", "scenario": "base", "recovery": 0.40,
        "confidence": 0.999, "n_sims": 1_000_000, "seed": 772, "n_bootstrap": 200,
    }
    if len(summary) != 1 or any(summary.iloc[0][field] != expected
                               for field, expected in reference_settings.items()):
        raise ValueError("Hedge targets require the reference Gaussian base run.")

    issuers = pd.read_csv(results / "results_GAUSS_base_issuers.csv")
    positions = pd.read_csv(ROOT / "data_v1" / "portfolio.csv")
    signed_notional = positions.groupby("issuer_id")["notional_signed_usd"].sum()

    # Rank by the reduction in VaR when an issuer is removed. Hedge its net long size.
    targets = issuers.nlargest(5, "incremental_var_usd")[
        ["issuer_id", "incremental_var_usd"]].copy()
    targets.insert(0, "rank", range(1, len(targets) + 1))
    targets["hedge_notional_usd"] = targets["issuer_id"].map(signed_notional)
    if len(targets) != 5 or not targets["hedge_notional_usd"].gt(0).all():
        raise ValueError("Expected five hedge targets with positive net long notional.")

    output = ROOT / "books" / "hedge_targets.csv"
    targets.to_csv(output, index=False)
    print(f"Wrote {output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
