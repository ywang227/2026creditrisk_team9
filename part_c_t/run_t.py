"""Run the Student-t part of the project without changing the published data.

Examples:
    python part_c_t/run_t.py                       # base book at the estimated nu
    python part_c_t/run_t.py --scenario all        # Part B's scenarios at nu_hat, then the nu sweep
    python part_c_t/run_t.py --scenario sweep      # base, nu_4, nu_8, nu_15, nu_30
    python part_c_t/run_t.py --n-sims 20000 --n-bootstrap 30 --output-dir results/smoke
    python part_c_t/run_t.py --positions book.csv --label hedge_a     # a scenario book

The engine is core/copula.py with model="T"; this file only chooses scenarios,
reads nu and writes results_T_<scenario>.csv next to the Gaussian files.
"""
import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import (CONFIDENCE, DEFAULT_SEED, load_inputs, run_model, save_results,
                  scale_loadings, validate_inputs, var_es)
# The named scenarios are defined once, in Part B's runner, so a scenario added
# there (a Pair A concentration or fallen-angel book) runs under Student-t too.
from part_b_gauss.run_gauss import NEEDS_EQUITY, override_suffix
from part_b_gauss.run_gauss import SCENARIOS as SHARED_SCENARIOS

# The nu sweep keeps the base book and changes only the degrees of freedom. The
# Gaussian limit of the sweep is results_GAUSS_base.csv; validate_t.py checks
# that a very large nu reproduces it.
NU_SWEEP = {"nu_4": 4.0, "nu_8": 8.0, "nu_15": 15.0, "nu_30": 30.0}


def read_nu(data_dir):
    """nu_estimate.csv is key/value, not a one-row table."""
    values = pd.read_csv(Path(data_dir) / "nu_estimate.csv", index_col=0).iloc[:, 0]
    return float(values.loc["nu_hat"])


def scenario_table(nu_hat):
    """name -> (recovery, universe transform, nu). Shared scenarios run at nu_hat."""
    table = {name: (recovery, transform, nu_hat)
             for name, (recovery, transform) in SHARED_SCENARIOS.items()}
    base_recovery, base_transform = SHARED_SCENARIOS["base"]
    for name, nu in NU_SWEEP.items():
        table[name] = (base_recovery, base_transform, nu)
    return table


def convergence_table(losses):
    """Each row uses a longer prefix of the same simulation, not a new seed."""
    sizes = [10_000, 50_000, 100_000, 250_000, 500_000, 1_000_000, len(losses)]
    rows = []
    for size in sorted(set(n for n in sizes if n <= len(losses))):
        var, es = var_es(losses[:size])
        rows.append({"n_sims": size, "var_usd": var, "es_usd": es})
    return pd.DataFrame(rows)


def nu_suffix(nu):
    """Tag a --nu override so it cannot overwrite a published scenario file."""
    return "" if nu is None else f"_nu{nu:g}".replace(".", "p")


def write_run_environment(args, nu_hat, summaries, out_path):
    """Record what produced these numbers; posix keys so platforms agree."""
    hashes = {}
    for name in ["universe.csv", "portfolio.csv", "nu_estimate.csv",
                 "inputs/equity_weekly.csv"]:
        path = args.data_dir / name
        if path.exists():
            hashes[f"{args.data_dir.name}/{name}"] = hashlib.sha256(
                path.read_bytes()).hexdigest()
    record = {
        "model": "T",
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.machine()}",
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "seed": args.seed,
        "n_sims_per_scenario": args.n_sims,
        "n_bootstrap": args.n_bootstrap,
        "confidence": args.confidence,
        "nu_hat": nu_hat,
        "scenarios": {info["scenario"]: info["nu"] for info in summaries},
        "run_utc": summaries[-1]["run_utc"],
        "input_sha256": hashes,
    }
    out_path.write_text(json.dumps(record, indent=2) + "\n")


def print_capital(summaries):
    """One readable capital block, so a stress run needs no CSV reading."""
    first = summaries[0]
    print("\n" + "=" * 78)
    print(f"Student-t 99.9% capital = VaR, {first['n_sims']:,} scenarios, seed {first['seed']}")
    print("=" * 78)
    print(f"{'scenario':<24}{'nu':>8}{'capital (VaR)':>16}{'ES':>16}{'ES / VaR':>10}")
    for info in summaries:
        print(f"{info['scenario']:<24}{info['nu']:>8.3f}{info['var_usd'] / 1e6:>14,.3f}mm"
              f"{info['es_usd'] / 1e6:>14,.3f}mm{info['es_usd'] / info['var_usd']:>10.3f}")
    if len(summaries) == 1:
        info = summaries[0]
        print(f"\n  recovery {info['recovery']:.0%}, LGD {1 - info['recovery']:.0%}"
              f", confidence {info['confidence']:.3%}")
        print(f"  VaR 95% bootstrap CI  [{info['ci_lo_usd'] / 1e6:,.3f}mm,"
              f" {info['ci_hi_usd'] / 1e6:,.3f}mm]")
        print(f"  ES  95% bootstrap CI  [{info['es_ci_lo_usd'] / 1e6:,.3f}mm,"
              f" {info['es_ci_hi_usd'] / 1e6:,.3f}mm]")
        print("  Bootstrap intervals are not reproducible across platforms; see README.")
    print("=" * 78)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data_v1")
    parser.add_argument("--positions", type=Path, help="Optional scenario/hedge positions CSV")
    parser.add_argument("--universe", type=Path,
                        help="Optional universe CSV, e.g. PDs after a downgrade")
    parser.add_argument("--label",
                        help="Scenario name for a --positions/--universe book (required with them)")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--scenario", default="base",
                        choices=list(SHARED_SCENARIOS) + list(NU_SWEEP) + ["sweep", "all"])
    parser.add_argument("--n-sims", type=int, default=1_000_000)
    parser.add_argument("--n-bootstrap", type=int, default=200)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--batch-size", type=int, default=10_000)
    parser.add_argument("--nu", type=float,
                        help="Override the degrees of freedom of every scenario in this run")
    parser.add_argument("--recovery", type=float,
                        help="Override the scenario's recovery, e.g. 0.30 for 70%% LGD")
    parser.add_argument("--loading-mult", type=float,
                        help="Scale a and b by this factor on top of the scenario")
    parser.add_argument("--confidence", type=float, default=CONFIDENCE,
                        help="Tail probability for VaR and ES (default 0.999)")
    args = parser.parse_args()

    custom_book = args.positions is not None or args.universe is not None
    if custom_book and not args.label:
        # Without a name the run would overwrite the published base-book files.
        parser.error("--positions/--universe need --label, e.g. --label fallen_angel")
    if args.label and not custom_book:
        parser.error("--label names a --positions/--universe book; it has no use alone")

    universe, positions = load_inputs(args.data_dir)
    if args.universe is not None:
        universe = pd.read_csv(args.universe)
    if args.positions is not None:
        positions = pd.read_csv(args.positions)
    validate_inputs(universe, positions)
    nu_hat = read_nu(args.data_dir)
    table = scenario_table(nu_hat)
    if args.scenario == "all":
        scenarios = list(table)
    elif args.scenario == "sweep":
        scenarios = ["base"] + list(NU_SWEEP)
    else:
        scenarios = [args.scenario]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    equity = None
    if NEEDS_EQUITY.intersection(scenarios):
        equity_path = args.data_dir / "inputs" / "equity_weekly.csv"
        if not equity_path.exists():
            raise ValueError(f"{sorted(NEEDS_EQUITY)} require inputs/equity_weekly.csv")
        equity = pd.read_csv(equity_path, parse_dates=["date"]).set_index("date")

    suffix = override_suffix(args.recovery, args.loading_mult) + nu_suffix(args.nu)
    summaries = []
    for scenario in scenarios:
        recovery, transform, nu = table[scenario]
        changed = universe if transform is None else transform(universe, equity)
        # Command line overrides apply on top of the named scenario.
        if args.recovery is not None:
            recovery = args.recovery
        if args.loading_mult is not None:
            changed = scale_loadings(changed, args.loading_mult)
        if args.nu is not None:
            nu = args.nu
        name = scenario
        if args.label:
            name = args.label if scenario == "base" else f"{args.label}_{scenario}"
        label = f"{name}{suffix}"
        print(f"Running {label}: {args.n_sims:,} scenarios, seed {args.seed}, "
              f"recovery {recovery:.0%}, nu {nu:.3f}", flush=True)
        result = run_model(changed, positions, scenario=label, model="T", nu=nu,
                           recovery=recovery, n_sims=args.n_sims, seed=args.seed,
                           confidence=args.confidence, n_bootstrap=args.n_bootstrap,
                           batch_size=args.batch_size)
        result["summary"]["run_utc"] = datetime.now(timezone.utc).isoformat()
        # Relative to the repository where possible, so the file reads the same
        # on every machine.
        source = args.positions or args.data_dir / "portfolio.csv"
        try:
            source = source.resolve().relative_to(ROOT).as_posix()
        except ValueError:
            source = str(source)
        result["summary"]["positions_source"] = source
        save_results(result, args.output_dir)
        summaries.append(result["summary"])
        print(f"  VaR ${result['summary']['var_usd']:,.0f}; ES ${result['summary']['es_usd']:,.0f}",
              flush=True)
        if scenario == "base":
            convergence_table(result["losses"]).to_csv(
                args.output_dir / f"convergence_T_{label}.csv", index=False)
        # Do not retain scenario loss arrays in the combined result table.
        del result

    combined = pd.DataFrame(summaries)
    baseline_label = f"{args.label or 'base'}{suffix}"
    if baseline_label in combined.scenario.values:
        baseline = combined.loc[combined.scenario == baseline_label, "capital_usd"].iloc[0]
        combined["change_vs_base_usd"] = combined.capital_usd - baseline
    tag = f"_{args.label}" if args.label else ""
    combined.to_csv(args.output_dir / f"t_summary{tag}{suffix}.csv", index=False)
    write_run_environment(args, nu_hat, summaries,
                          args.output_dir / f"run_environment_T{tag}{suffix}.json")
    print_capital(summaries)


if __name__ == "__main__":
    main()
