"""Compute paired Monte Carlo intervals for the eight Student-t stress books."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd


def paired_intervals(base, scenario, confidence, replications, seed, var_es):
    """Resample the same simulation rows from both books in each replicate."""
    if base.shape != scenario.shape or base.ndim != 1 or not len(base):
        raise ValueError("Expected two aligned, nonempty loss vectors")
    if replications < 2:
        raise ValueError("Use at least two bootstrap replications")

    rng = np.random.default_rng(seed)
    deltas = np.empty((replications, 2))
    for replicate in range(replications):
        rows = rng.integers(len(base), size=len(base))
        base_metrics = np.asarray(var_es(base[rows], confidence))
        scenario_metrics = np.asarray(var_es(scenario[rows], confidence))
        deltas[replicate] = scenario_metrics - base_metrics
    return np.quantile(deltas, [0.025, 0.975], axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path, help="Repository root")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n-sims", type=int, default=1_000_000)
    parser.add_argument("--n-bootstrap", type=int, default=200)
    args = parser.parse_args()
    sys.path.insert(0, str(args.project.resolve()))

    from core import (CONFIDENCE, DEFAULT_SEED, load_inputs, portfolio_losses,
                      prepare_issuers, simulate_defaults, var_es)
    from part_c_t.run_experiments import RECOVERY, build_book, read_manifest
    from part_c_t.run_t import read_nu

    data = args.project / "data_v1"
    universe, positions = load_inputs(data)
    nu = read_nu(data)
    manifest = args.project / "part_c_t" / "experiments_manifest.csv"

    def losses_for(issuer_universe, book_positions):
        issuers = prepare_issuers(issuer_universe, book_positions, RECOVERY)
        defaults = simulate_defaults(
            issuers, n_sims=args.n_sims, seed=DEFAULT_SEED, model="T", nu=nu
        )
        return portfolio_losses(defaults, issuers.loss_if_default_usd.to_numpy())

    base = losses_for(universe, positions)
    base_metrics = var_es(base, CONFIDENCE)
    results = []
    for spec in read_manifest(manifest):
        if spec.kind != "stress":
            continue
        print(f"Pairing {spec.label}", flush=True)
        scenario = losses_for(*build_book(spec, universe, positions))
        stressed_metrics = var_es(scenario, CONFIDENCE)
        bounds = paired_intervals(
            base, scenario, CONFIDENCE, args.n_bootstrap, DEFAULT_SEED + 1, var_es
        )
        row = {
            "model": "T", "scenario": spec.label, "n_sims": args.n_sims,
            "seed": DEFAULT_SEED, "bootstrap_seed": DEFAULT_SEED + 1,
            "n_bootstrap": args.n_bootstrap, "confidence": CONFIDENCE,
            "nu": nu, "recovery": RECOVERY,
        }
        for index, metric in enumerate(("var", "es")):
            low, high = bounds[:, index]
            row[f"base_{metric}_usd"] = base_metrics[index]
            row[f"{metric}_usd"] = stressed_metrics[index]
            row[f"delta_{metric}_usd"] = stressed_metrics[index] - base_metrics[index]
            row[f"delta_{metric}_ci_lo_usd"] = low
            row[f"delta_{metric}_ci_hi_usd"] = high
            row[f"{metric}_status"] = (
                "within simulation noise" if low <= 0 <= high else "excludes zero"
            )
        results.append(row)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
