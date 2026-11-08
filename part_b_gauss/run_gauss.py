"""Run the Gaussian part of the project without changing the published data.

Examples:
    python part_b_gauss/run_gauss.py
    python part_b_gauss/run_gauss.py --scenario all
    python part_b_gauss/run_gauss.py --n-sims 20000 --n-bootstrap 30
"""
import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import (DEFAULT_SEED, compare_equity_correlations, load_inputs,
                  loading_summary, run_model, save_results, scale_loadings,
                  stress_2020_loadings, validate_inputs, var_es)
SCENARIOS = ["base", "lgd75", "load_up25", "load_down25", "load_2020"]


def convergence_table(losses):
    """Each row uses a longer prefix of the same simulation, not a new seed."""
    sizes = [10_000, 50_000, 100_000, 250_000, 500_000, 1_000_000, len(losses)]
    rows = []
    for size in sorted(set(n for n in sizes if n <= len(losses))):
        var, es = var_es(losses[:size])
        rows.append({"n_sims": size, "var_usd": var, "es_usd": es})
    return pd.DataFrame(rows)


def save_plots(result, output_dir):
    convergence = convergence_table(result["losses"])
    convergence.to_csv(output_dir / "convergence_GAUSS_base.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 4))
    for column, label in [("var_usd", "VaR 99.9%"), ("es_usd", "ES 99.9%")]:
        ax.plot(convergence.n_sims, convergence[column] / 1e6, "o-", label=label)
    ax.set(xlabel="Number of scenarios", ylabel="USD millions",
           title="Gaussian capital convergence")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_dir / "convergence_GAUSS_base.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    top = result["issuers"].nlargest(10, "contribution_usd").sort_values("contribution_usd")
    ax.barh(top.issuer_id, top.contribution_usd / 1e6)
    ax.set(xlabel="ES contribution in USD millions", title="Largest Gaussian tail contributors")
    fig.tight_layout()
    fig.savefig(output_dir / "top_issuers_GAUSS_base.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data_v1")
    parser.add_argument("--positions", type=Path, help="Optional scenario/hedge positions CSV")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--scenario", choices=SCENARIOS + ["all"], default="base")
    parser.add_argument("--n-sims", type=int, default=1_000_000)
    parser.add_argument("--n-bootstrap", type=int, default=200)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--batch-size", type=int, default=10_000)
    args = parser.parse_args()
    universe, positions = load_inputs(args.data_dir)
    if args.positions is not None:
        positions = pd.read_csv(args.positions)
        validate_inputs(universe, positions)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    loading_summary(universe).to_csv(args.output_dir / "loading_summary.csv", index=False)

    scenarios = SCENARIOS if args.scenario == "all" else [args.scenario]
    equity_path = args.data_dir / "inputs" / "equity_weekly.csv"
    equity = None
    if equity_path.exists():
        equity = pd.read_csv(equity_path, parse_dates=["date"]).set_index("date")
        pairs = compare_equity_correlations(universe, equity)
        pairs.to_csv(args.output_dir / "equity_correlation_pairs.csv", index=False)
    if "load_2020" in scenarios and equity is None:
        raise ValueError("load_2020 requires inputs/equity_weekly.csv")

    summaries = []
    for scenario in scenarios:
        changed = universe
        recovery = 0.40
        if scenario == "lgd75":
            recovery = 0.25  # 25% recovery and 75% LGD are the same sensitivity.
        elif scenario == "load_up25":
            changed = scale_loadings(universe, 1.25)
        elif scenario == "load_down25":
            changed = scale_loadings(universe, 0.75)
        elif scenario == "load_2020":
            changed = stress_2020_loadings(universe, equity)
            changed.to_csv(args.output_dir / "loadings_2020.csv", index=False)
        print(f"Running {scenario}: {args.n_sims:,} scenarios, seed {args.seed}", flush=True)
        result = run_model(changed, positions, scenario=scenario, recovery=recovery,
                           n_sims=args.n_sims, seed=args.seed,
                           n_bootstrap=args.n_bootstrap, batch_size=args.batch_size)
        result["summary"]["run_utc"] = datetime.now(timezone.utc).isoformat()
        result["summary"]["positions_source"] = str(args.positions or args.data_dir / "portfolio.csv")
        save_results(result, args.output_dir)
        summaries.append(result["summary"])
        print(f"  VaR ${result['summary']['var_usd']:,.0f}; ES ${result['summary']['es_usd']:,.0f}",
              flush=True)
        if scenario == "base":
            save_plots(result, args.output_dir)
        # Do not retain scenario loss arrays in the combined result table.
        del result
    combined = pd.DataFrame(summaries)
    combined.to_csv(args.output_dir / "gaussian_summary.csv", index=False)
    if "base" in combined.scenario.values:
        baseline = combined.loc[combined.scenario == "base", "capital_usd"].iloc[0]
        combined["change_vs_base_usd"] = combined.capital_usd - baseline
        combined.to_csv(args.output_dir / "gaussian_summary.csv", index=False)


if __name__ == "__main__":
    main()
