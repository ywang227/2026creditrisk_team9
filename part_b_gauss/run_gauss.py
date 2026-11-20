"""Run the Gaussian part of the project without changing the published data.

Examples:
    python part_b_gauss/run_gauss.py
    python part_b_gauss/run_gauss.py --scenario all
    python part_b_gauss/run_gauss.py --n-sims 20000 --n-bootstrap 30 --output-dir results/smoke
    python part_b_gauss/run_gauss.py --universe books/fallen_angel_universe.csv --label fallen_angel
    python part_b_gauss/run_gauss.py --positions books/conc_len_20pct.csv --label conc_len_20pct
"""
import argparse
import hashlib
import json
import platform
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import (CONFIDENCE, DEFAULT_SEED, compare_equity_correlations, load_inputs,
                  loading_summary, run_model, save_results, scale_loadings,
                  stress_2020_loadings, validate_inputs, var_es)

# Each named scenario is (recovery, universe transform). The transform takes the
# published universe plus the weekly equity table and returns the universe to
# simulate; None uses it unchanged. Pair A's published books use --positions
# or --universe, leaving these shared assumption scenarios available to Part C.
SCENARIOS = {
    "base": (0.40, None),
    "lgd75": (0.25, None),  # 25% recovery and 75% LGD are the same sensitivity.
    "load_up25": (0.40, lambda universe, equity: scale_loadings(universe, 1.25)),
    "load_down25": (0.40, lambda universe, equity: scale_loadings(universe, 0.75)),
    "load_2020": (0.40, lambda universe, equity: stress_2020_loadings(universe, equity)),
}
NEEDS_EQUITY = {"load_2020"}


def convergence_table(losses):
    """Each row uses a longer prefix of the same simulation, not a new seed."""
    sizes = [10_000, 50_000, 100_000, 250_000, 500_000, 1_000_000, len(losses)]
    rows = []
    for size in sorted(set(n for n in sizes if n <= len(losses))):
        var, es = var_es(losses[:size])
        rows.append({"n_sims": size, "var_usd": var, "es_usd": es})
    return pd.DataFrame(rows)


def save_plots(result, output_dir, label):
    convergence = convergence_table(result["losses"])
    convergence.to_csv(output_dir / f"convergence_GAUSS_{label}.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 4))
    for column, series_label in [("var_usd", "VaR 99.9%"), ("es_usd", "ES 99.9%")]:
        ax.plot(convergence.n_sims, convergence[column] / 1e6, "o-", label=series_label)
    ax.set(xlabel="Number of scenarios", ylabel="USD millions",
           title="Gaussian capital convergence")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_dir / f"convergence_GAUSS_{label}.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    top = result["issuers"].nlargest(10, "contribution_usd").sort_values("contribution_usd")
    ax.barh(top.issuer_id, top.contribution_usd / 1e6)
    ax.set(xlabel="ES contribution in USD millions", title="Largest Gaussian tail contributors")
    fig.tight_layout()
    fig.savefig(output_dir / f"top_issuers_GAUSS_{label}.png", dpi=180)
    plt.close(fig)


def override_suffix(recovery, loading_mult):
    """Tag ad-hoc stress runs so they cannot overwrite the published scenario files."""
    parts = []
    if recovery is not None:
        parts.append(f"rec{round(recovery * 100)}")
    if loading_mult is not None:
        parts.append(f"mult{round(loading_mult * 100)}")
    return "".join(f"_{part}" for part in parts)


def source_name(path):
    """Use a portable path for inputs inside the repository."""
    path = path.resolve()
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def validate_custom_universe(base, changed):
    """Keep each shared random draw assigned to the same issuer and sector."""
    base_sectors = base.set_index("issuer_id").sector.sort_index()
    changed_sectors = changed.set_index("issuer_id").sector.sort_index()
    if not base_sectors.index.equals(changed_sectors.index):
        raise ValueError("--universe must contain the same issuer IDs as the base universe")
    if not base_sectors.equals(changed_sectors):
        raise ValueError("--universe must retain each base issuer's sector")


def write_run_environment(args, summaries, out_path):
    """Record what produced these numbers, so a reader can tell runs apart.

    Input hashes use posix keys so a Windows run and a macOS run of the same
    data package produce the same JSON.
    """
    inputs = ["universe.csv", "portfolio.csv", "inputs/equity_weekly.csv"]
    hashes = {}
    for name in inputs:
        path = args.data_dir / name
        if path.exists():
            hashes[f"{args.data_dir.name}/{name}"] = hashlib.sha256(
                path.read_bytes()).hexdigest()
    for path in (args.positions, args.universe):
        if path is not None:
            hashes[source_name(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    record = {
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.machine()}",
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__,
        "seed": args.seed,
        "n_sims_per_scenario": args.n_sims,
        "n_bootstrap": args.n_bootstrap,
        "confidence": args.confidence,
        "scenarios": [info["scenario"] for info in summaries],
        "run_utc": summaries[-1]["run_utc"],
        "input_sha256": hashes,
    }
    out_path.write_text(json.dumps(record, indent=2) + "\n")


def print_capital(summaries):
    """One readable capital block, so a stress run needs no CSV reading."""
    first = summaries[0]
    print("\n" + "=" * 72)
    print(f"99.9% capital = VaR, {first['n_sims']:,} scenarios, seed {first['seed']}")
    print("=" * 72)
    print(f"{'scenario':<26}{'capital (VaR)':>16}{'ES':>16}{'ES / VaR':>10}")
    for info in summaries:
        ratio = info["es_usd"] / info["var_usd"] if info["var_usd"] else float("nan")
        print(f"{info['scenario']:<26}{info['var_usd'] / 1e6:>14,.3f}mm"
              f"{info['es_usd'] / 1e6:>14,.3f}mm{ratio:>10.3f}")
    if len(summaries) == 1:
        info = summaries[0]
        print(f"\n  recovery {info['recovery']:.0%}, LGD {1 - info['recovery']:.0%}"
              f", confidence {info['confidence']:.3%}")
        print(f"  VaR 95% bootstrap CI  [{info['ci_lo_usd'] / 1e6:,.3f}mm,"
              f" {info['ci_hi_usd'] / 1e6:,.3f}mm]")
        print(f"  ES  95% bootstrap CI  [{info['es_ci_lo_usd'] / 1e6:,.3f}mm,"
              f" {info['es_ci_hi_usd'] / 1e6:,.3f}mm]")
        print("  Bootstrap intervals are not reproducible across platforms; see README.")
    print("=" * 72)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data_v1")
    book = parser.add_mutually_exclusive_group()
    book.add_argument("--positions", type=Path, help="Complete replacement positions CSV")
    book.add_argument("--universe", type=Path, help="Complete replacement universe CSV")
    parser.add_argument("--label", help="Scenario name for a replacement positions or universe CSV")
    parser.add_argument("--output-dir", type=Path,
                        help="Output directory (default: results/gaussian_stress for replacement "
                             "books, results otherwise)")
    parser.add_argument("--scenario", choices=list(SCENARIOS) + ["all"], default="base")
    parser.add_argument("--n-sims", type=int, default=1_000_000)
    parser.add_argument("--n-bootstrap", type=int, default=200)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--batch-size", type=int, default=10_000)
    parser.add_argument("--recovery", type=float,
                        help="Override the scenario's recovery, e.g. 0.30 for 70%% LGD")
    parser.add_argument("--loading-mult", type=float,
                        help="Scale a and b by this factor on top of the scenario")
    parser.add_argument("--confidence", type=float, default=CONFIDENCE,
                        help="Tail probability for VaR and ES (default 0.999)")
    parser.add_argument("--save-losses", action="store_true",
                        help="Save ordered losses and issuer-sector mapping for paired intervals")
    args = parser.parse_args()
    custom_book = args.positions is not None or args.universe is not None
    if custom_book and not args.label:
        parser.error("--positions and --universe require --label")
    if args.label is not None:
        if not custom_book:
            parser.error("--label requires --positions or --universe")
        if not re.fullmatch(r"[a-z0-9]+(?:_[a-z0-9]+)*", args.label):
            parser.error("--label must use lowercase letters, digits and single underscores")
        override = r"(?:rec\d+(?:_mult\d+)?|mult\d+)"
        reserved = (args.label in set(SCENARIOS) | {"all"}
                    or args.label.endswith(("_issuers", "_blocks"))
                    or re.fullmatch(override, args.label)
                    or any(re.fullmatch(f"{name}_{override}", args.label) for name in SCENARIOS))
        if reserved:
            parser.error(f"--label {args.label!r} is reserved")
    if custom_book and (args.scenario != "base" or args.recovery is not None
                        or args.loading_mult is not None):
        parser.error("A replacement book must run against base without assumption overrides")

    base_universe, positions = load_inputs(args.data_dir)
    universe = base_universe
    if args.universe is not None:
        universe = pd.read_csv(args.universe)
    if args.positions is not None:
        positions = pd.read_csv(args.positions)
    if custom_book:
        validate_inputs(universe, positions)
    if args.universe is not None:
        validate_custom_universe(base_universe, universe)
    loss_dir = (args.output_dir or ROOT / "results") / "loss_vectors"
    if args.output_dir is None:
        args.output_dir = ROOT / "results"
        if custom_book:
            args.output_dir /= "gaussian_stress"
    args.output_dir.mkdir(parents=True, exist_ok=True)

    suffix = override_suffix(args.recovery, args.loading_mult)
    tag = f"_{args.label}" if args.label else ""
    scenarios = list(SCENARIOS) if args.scenario == "all" else [args.scenario]
    equity_path = args.data_dir / "inputs" / "equity_weekly.csv"
    equity = None
    if not custom_book:
        loading_summary(universe).to_csv(args.output_dir / "loading_summary.csv", index=False)
        if equity_path.exists():
            equity = pd.read_csv(equity_path, parse_dates=["date"]).set_index("date")
            pairs = compare_equity_correlations(universe, equity)
            pairs.to_csv(args.output_dir / "equity_correlation_pairs.csv", index=False)
    if equity is None and NEEDS_EQUITY.intersection(scenarios):
        raise ValueError(f"{sorted(NEEDS_EQUITY)} require inputs/equity_weekly.csv")

    summaries = []
    for scenario in scenarios:
        recovery, transform = SCENARIOS[scenario]
        changed = universe if transform is None else transform(universe, equity)
        # Ad-hoc assumption overrides on the original book keep their own suffix.
        if args.recovery is not None:
            recovery = args.recovery
        if args.loading_mult is not None:
            changed = scale_loadings(changed, args.loading_mult)
        label = f"{args.label or scenario}{suffix}"
        if scenario == "load_2020":
            changed.to_csv(args.output_dir / f"loadings_2020{suffix}.csv", index=False)
        print(f"Running {label}: {args.n_sims:,} scenarios, seed {args.seed}, "
              f"recovery {recovery:.0%}", flush=True)
        result = run_model(changed, positions, scenario=label, recovery=recovery,
                           n_sims=args.n_sims, seed=args.seed, confidence=args.confidence,
                           n_bootstrap=args.n_bootstrap, batch_size=args.batch_size)
        result["summary"]["run_utc"] = datetime.now(timezone.utc).isoformat()
        result["summary"]["positions_source"] = source_name(args.positions or args.data_dir / "portfolio.csv")
        if args.universe is not None:
            result["summary"]["universe_source"] = source_name(args.universe)
        save_results(result, args.output_dir)
        if args.save_losses:
            loss_dir.mkdir(exist_ok=True)
            # Use the engine's issuer order, which also determines its factor draws.
            issuer_mapping = result["issuers"][["issuer_id", "sector"]].to_numpy(dtype=str)
            np.savez(loss_dir / f"GAUSS_{label}.npz", losses=result["losses"],
                     issuer_mapping=issuer_mapping)
        summaries.append(result["summary"])
        print(f"  VaR ${result['summary']['var_usd']:,.0f}; ES ${result['summary']['es_usd']:,.0f}",
              flush=True)
        if scenario == "base" and not custom_book:
            save_plots(result, args.output_dir, label)
        # Do not retain scenario loss arrays in the combined result table.
        del result
    if not custom_book:
        combined = pd.DataFrame(summaries)
        baseline_label = f"base{suffix}"
        if baseline_label in combined.scenario.values:
            baseline = combined.loc[combined.scenario == baseline_label, "capital_usd"].iloc[0]
            combined["change_vs_base_usd"] = combined.capital_usd - baseline
        combined.to_csv(args.output_dir / f"gaussian_summary{suffix}.csv", index=False)
    write_run_environment(args, summaries, args.output_dir / f"run_environment{tag}{suffix}.json")
    print_capital(summaries)


if __name__ == "__main__":
    main()
