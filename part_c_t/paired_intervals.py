"""Paired-difference intervals for the noise rule, for every copula change in results/.

Run after the runners and run_experiments.py, before compare_models.py:
    python part_c_t/paired_intervals.py
    python part_c_t/paired_intervals.py --labels hedge_a hedge_b   # just these, merged in

Standard v2.0, section 1.3: a copula change counts as real only if the 95%
bootstrap interval of the paired difference excludes zero. A scenario run and
its base use the same 1,000,000 draws, so their losses pair up scenario by
scenario. Each of 200 bootstrap samples (seed 773) draws scenario indices with
replacement; the same indices are applied to both runs, and the sample's
difference is the scenario's VaR (ES) minus the base VaR (ES). The 2.5% and
97.5% quantiles are the interval.

The runners do not keep loss vectors, so this script simulates each run again
with the base run's settings. Every simulated VaR and ES is checked against the
results_<MODEL>_<scenario>.csv already in the results folder; a row whose file
does not match (a book changed after its run, say) is written with
matches_results False, and compare_models.py does not use it.

Covered, for the Student-t copula (Pair C's model): the assumption scenarios
(lgd75, the loading scenarios, the nu sweep), gaussian_limit (the Gaussian
base against the Student-t base, the end of the nu sweep; the Gaussian base is
only read, never written) and every stress book and hedge in the manifest.
The Gaussian results belong to Pair B; --models GAUSS computes theirs the same
way, if they want it. SA is deterministic and gets no interval.

Writes paired_intervals.csv in the results folder, one row per model and scenario.
The interval code lives here, in Part C, rather than in core/: it only reads
the shared engine's public functions.
"""
import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import (CONFIDENCE, DEFAULT_SEED, load_inputs, portfolio_losses, prepare_issuers,
                  simulate_defaults, var_es)
from part_b_gauss.run_gauss import NEEDS_EQUITY
from part_b_gauss.run_gauss import SCENARIOS as GAUSS_SCENARIOS
from part_c_t.run_experiments import RECOVERY, build_book, check_experiment, read_manifest
from part_c_t.run_t import read_nu, scenario_table

MODELS = ["GAUSS", "T"]
# Noise labels are computed for Student-t, Pair C's model. When Pair B's Gaussian
# book runs are in results/ and the team wants their labels from this script too,
# swap the two lines below (or run with --models GAUSS T).
DEFAULT_MODELS = ["T"]
# DEFAULT_MODELS = ["GAUSS", "T"]
OUTPUT = "paired_intervals.csv"
NOISE = "within simulation noise"
REAL = "excludes zero"


def paired_replicates(losses, confidence=CONFIDENCE, n_bootstrap=200, seed=DEFAULT_SEED + 1):
    """VaR and ES of one loss vector on each paired bootstrap sample (n_bootstrap x 2).

    Sample k draws len(losses) scenario indices with replacement from a fresh
    generator at `seed`, so two runs of the same length see exactly the same
    indices in every sample. That is what pairs them: a run and its base are
    evaluated on identical resampled scenarios, and the base replicates can be
    computed once and reused for every scenario compared with it.
    """
    losses = np.asarray(losses, dtype=float)
    if n_bootstrap < 2:
        raise ValueError("Use at least two bootstrap replications")
    rng = np.random.default_rng(seed)
    replicates = np.empty((n_bootstrap, 2))
    for k in range(n_bootstrap):
        rows = rng.integers(len(losses), size=len(losses))
        replicates[k] = var_es(losses[rows], confidence)
    return replicates


def paired_change_intervals(base_losses, scenario_losses, confidence=CONFIDENCE,
                            n_bootstrap=200, seed=DEFAULT_SEED + 1, base_replicates=None):
    """95% interval of (scenario - base) for VaR and ES, and the noise rule's label.

    Both runs must come from the same simulated scenarios (same seed and count,
    common random numbers), so their losses pair up row by row. A change is
    real only if its interval excludes zero (standard, section 1.3).
    """
    base_losses = np.asarray(base_losses, dtype=float)
    scenario_losses = np.asarray(scenario_losses, dtype=float)
    if base_losses.shape != scenario_losses.shape or base_losses.ndim != 1 \
            or not len(base_losses):
        raise ValueError("Expected two aligned, nonempty loss vectors")
    if base_replicates is None:
        base_replicates = paired_replicates(base_losses, confidence, n_bootstrap, seed)
    if base_replicates.shape != (n_bootstrap, 2):
        raise ValueError("base_replicates must come from the same n_bootstrap")
    deltas = paired_replicates(scenario_losses, confidence, n_bootstrap, seed) - base_replicates
    low, high = np.quantile(deltas, [0.025, 0.975], axis=0)
    label = lambda lo, hi: NOISE if lo <= 0 <= hi else REAL
    return {"diff_ci_lo_usd": float(low[0]), "diff_ci_hi_usd": float(high[0]),
            "es_diff_ci_lo_usd": float(low[1]), "es_diff_ci_hi_usd": float(high[1]),
            "noise": label(low[0], high[0]), "es_noise": label(low[1], high[1])}


def simulate_losses(universe, positions, model="GAUSS", nu=None, recovery=0.40,
                    n_sims=1_000_000, seed=DEFAULT_SEED, batch_size=10_000):
    """Portfolio loss per scenario, exactly as core.run_model() simulates it, no attribution."""
    issuers = prepare_issuers(universe, positions, recovery)
    defaults = simulate_defaults(issuers, n_sims, seed, batch_size, model, nu)
    return portfolio_losses(defaults, issuers.loss_if_default_usd.to_numpy(), batch_size)


def run_settings(results_dir, model):
    """Seed, scenario count and bootstrap count of the base run everything is paired with."""
    path = results_dir / f"results_{model}_base.csv"
    if not path.exists():
        raise SystemExit(f"No {path.name}; run the base scenario first")
    summary = pd.read_csv(path).iloc[0]
    return int(summary.n_sims), int(summary.seed), int(summary.n_bootstrap)


def published(results_dir, model, scenario):
    path = results_dir / f"results_{model}_{scenario}.csv"
    return pd.read_csv(path).iloc[0] if path.exists() else None


def jobs(model, universe, positions, nu_hat, equity, experiments, wanted):
    """(scenario, kind, universe, positions, recovery, nu) for every run to pair with base."""
    if model == "GAUSS":
        table = {name: (recovery, transform, None)
                 for name, (recovery, transform) in GAUSS_SCENARIOS.items()}
    else:
        table = scenario_table(nu_hat)
    for name, (recovery, transform, nu) in table.items():
        if name == "base" or (wanted and name not in wanted):
            continue
        changed = universe if transform is None else transform(universe, equity)
        yield name, "assumption", changed, positions, recovery, nu
    for spec in experiments:
        if wanted and spec.label not in wanted:
            continue
        book_universe, book_positions = build_book(spec, universe, positions)
        yield spec.label, spec.kind, book_universe, book_positions, RECOVERY, \
            nu_hat if model == "T" else None


def row_for(model, scenario, kind, nu, recovery, settings, base, losses, file, intervals):
    n_sims, seed, n_bootstrap = settings
    var, es = var_es(losses, CONFIDENCE)
    matches = file is not None and np.isclose(var, file.var_usd, rtol=1e-12, atol=1e-3) \
        and np.isclose(es, file.es_usd, rtol=1e-12, atol=1e-3)
    return {"model": model, "scenario": scenario, "kind": kind, "n_sims": n_sims, "seed": seed,
            "bootstrap_seed": seed + 1, "n_bootstrap": n_bootstrap, "confidence": CONFIDENCE,
            "nu": nu, "recovery": recovery,
            "base_var_usd": base[0], "var_usd": var, "delta_var_usd": var - base[0],
            "diff_ci_lo_usd": intervals["diff_ci_lo_usd"],
            "diff_ci_hi_usd": intervals["diff_ci_hi_usd"], "noise": intervals["noise"],
            "base_es_usd": base[1], "es_usd": es, "delta_es_usd": es - base[1],
            "es_diff_ci_lo_usd": intervals["es_diff_ci_lo_usd"],
            "es_diff_ci_hi_usd": intervals["es_diff_ci_hi_usd"], "es_noise": intervals["es_noise"],
            "matches_results": bool(matches),
            "run_utc": datetime.now(timezone.utc).isoformat()}


def write_table(rows, path):
    """Merge into an existing table, replacing the model-scenario pairs run again."""
    new = pd.DataFrame(rows)
    if path.exists() and len(new):
        old = pd.read_csv(path)
        rerun = new.set_index(["model", "scenario"]).index
        new = pd.concat([old[~old.set_index(["model", "scenario"]).index.isin(rerun)], new],
                        ignore_index=True)
    order = {"assumption": 0, "stress": 1, "hedge": 2}
    new = (new.assign(_m=new.model.map({m: i for i, m in enumerate(MODELS)}),
                      _k=new.kind.map(order))
           .sort_values(["_m", "_k", "scenario"]).drop(columns=["_m", "_k"]))
    new.to_csv(path, index=False)
    return new


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data_v1")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--manifest", type=Path,
                        default=ROOT / "part_c_t" / "experiments_manifest.csv")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=DEFAULT_MODELS,
                        help="Default T. GAUSS is Pair B's model; run it only on their request")
    parser.add_argument("--labels", nargs="+",
                        help="Only these scenarios or experiments; the rest of the table is kept")
    parser.add_argument("--batch-size", type=int, default=10_000)
    args = parser.parse_args()

    universe, positions = load_inputs(args.data_dir)
    nu_hat = read_nu(args.data_dir)
    experiments = read_manifest(args.manifest) if args.manifest.exists() else []
    for spec in experiments:
        check_experiment(spec)
    equity_path = args.data_dir / "inputs" / "equity_weekly.csv"
    equity = (pd.read_csv(equity_path, parse_dates=["date"]).set_index("date")
              if equity_path.exists() else None)
    wanted = set(args.labels or [])
    if equity is None and (not wanted or NEEDS_EQUITY & wanted):
        raise SystemExit(f"{sorted(NEEDS_EQUITY)} need inputs/equity_weekly.csv")

    rows, stale = [], []
    base_losses = {}
    # gaussian_limit needs the Gaussian base losses: simulated again here and checked
    # against results_GAUSS_base.csv, which is only read.
    for model in [m for m in MODELS if m in args.models or (m == "GAUSS" and "T" in args.models)]:
        settings = run_settings(args.results_dir, model)
        n_sims, seed, n_bootstrap = settings
        nu = nu_hat if model == "T" else None
        print(f"{model}: base, {n_sims:,} scenarios, seed {seed}", flush=True)
        losses = simulate_losses(universe, positions, model, nu, RECOVERY, n_sims, seed,
                                 args.batch_size)
        base_file = published(args.results_dir, model, "base")
        base = var_es(losses, CONFIDENCE)
        if not (np.isclose(base[0], base_file.var_usd, rtol=1e-12, atol=1e-3)
                and np.isclose(base[1], base_file.es_usd, rtol=1e-12, atol=1e-3)):
            raise SystemExit(f"results_{model}_base.csv does not reproduce on this machine "
                             f"(VaR {base[0]:,.0f} against {base_file.var_usd:,.0f}); "
                             "run the regression test before pairing anything with it")
        base_losses[model] = losses
        if model not in args.models:
            continue
        replicates = paired_replicates(losses, CONFIDENCE, n_bootstrap, seed + 1)

        def pair(scenario, kind, scenario_losses, file, nu, recovery):
            intervals = paired_change_intervals(losses, scenario_losses, CONFIDENCE,
                                                n_bootstrap, seed + 1, replicates)
            row = row_for(model, scenario, kind, nu, recovery, settings, base,
                          scenario_losses, file, intervals)
            rows.append(row)
            if not row["matches_results"]:
                stale.append(f"{model} {scenario}")
            print(f"  {scenario:<18} dVaR {row['delta_var_usd'] / 1e6:+9.3f}mm "
                  f"[{row['diff_ci_lo_usd'] / 1e6:+.3f}, {row['diff_ci_hi_usd'] / 1e6:+.3f}] "
                  f"{row['noise']}" + ("" if row["matches_results"] else "  (results file differs)"),
                  flush=True)

        for scenario, kind, book_universe, book_positions, recovery, scenario_nu in jobs(
                model, universe, positions, nu_hat, equity, experiments, wanted):
            file = published(args.results_dir, model, scenario)
            if file is None:
                print(f"  {scenario:<18} no results_{model}_{scenario}.csv; skipped", flush=True)
                continue
            scenario_losses = simulate_losses(book_universe, book_positions, model,
                                              scenario_nu, recovery, n_sims, seed,
                                              args.batch_size)
            pair(scenario, kind, scenario_losses, file, scenario_nu, recovery)
        if model == "T" and (not wanted or "gaussian_limit" in wanted):
            # The nu -> infinity end of the sweep: the Gaussian base on the same normals.
            pair("gaussian_limit", "assumption", base_losses["GAUSS"],
                 published(args.results_dir, "GAUSS", "base"), np.inf, RECOVERY)

    table = write_table(rows, args.results_dir / OUTPUT)
    print(f"\nWrote {args.results_dir / OUTPUT}: {len(table)} rows; "
          f"{(table.noise == NOISE).sum()} VaR changes within noise")
    if stale:
        print("Results files that do not match a fresh simulation (left out of the comparison "
              "tables until rerun): " + ", ".join(stale))


if __name__ == "__main__":
    main()
