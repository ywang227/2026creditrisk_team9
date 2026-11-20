"""Add paired VaR and ES intervals to the Gaussian stress results.

First run run_gauss.py with --save-losses. Each bundle contains its loss vector
in simulation order and the issuer-sector mapping used for the random draws.
"""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import CONFIDENCE, DEFAULT_SEED, var_es
from part_b_gauss.run_gauss import SCENARIOS
from part_c_t.compare_models import result_table_path
from part_c_t.run_experiments import read_manifest
from part_c_t.run_t_paired_stress import paired_intervals


def read_run(results_dir, scenario):
    """Check that the saved losses match the summary and the reference settings."""
    summary = pd.read_csv(result_table_path(results_dir, "GAUSS", scenario)).iloc[0]
    bundle = results_dir / "loss_vectors" / f"GAUSS_{scenario}.npz"
    if not bundle.exists():
        raise FileNotFoundError(f"{bundle.name} is missing; rerun {scenario} with --save-losses")
    with np.load(bundle, allow_pickle=False) as saved:
        losses = saved["losses"]
        issuer_mapping = saved["issuer_mapping"]
    expected = ("GAUSS", scenario, 1_000_000, DEFAULT_SEED, 200, CONFIDENCE)
    actual = tuple(summary[field] for field in (
        "model", "scenario", "n_sims", "seed", "n_bootstrap", "confidence"))
    if actual != expected or losses.shape != (1_000_000,):
        raise ValueError(f"{scenario}: paired reporting requires the reference run settings")
    if not np.allclose(var_es(losses, CONFIDENCE), [summary.var_usd, summary.es_usd],
                       atol=0.01, rtol=0):
        raise ValueError(f"{scenario}: saved losses do not match the result summary")
    return summary, losses, issuer_mapping


def noise_label(low, high):
    return "within simulation noise" if low <= 0 <= high else "excludes zero"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--scenario", nargs="+", help="IDs to pair. Defaults to all published stresses")
    args = parser.parse_args()
    results_dir = args.results_dir
    manifest = ROOT / "part_c_t" / "experiments_manifest.csv"
    scenarios = args.scenario or [
        *[spec.label for spec in read_manifest(manifest) if spec.kind == "stress"],
        *[name for name in SCENARIOS if name != "base"],
    ]
    base_summary, base_losses, base_mapping = read_run(results_dir, "base")
    rows = []
    for name in scenarios:
        print(f"Pairing {name}", flush=True)
        summary, losses, issuer_mapping = read_run(results_dir, name)
        if not np.array_equal(base_mapping, issuer_mapping):
            raise ValueError(f"{name}: issuer-sector mapping differs from base; losses cannot be paired")
        bounds = paired_intervals(base_losses, losses, CONFIDENCE, 200, DEFAULT_SEED + 1, var_es)
        var_low, es_low = bounds[0]
        var_high, es_high = bounds[1]
        rows.append({
            "model": "GAUSS", "scenario": name, "n_sims": 1_000_000,
            "seed": DEFAULT_SEED, "bootstrap_seed": DEFAULT_SEED + 1,
            "n_bootstrap": 200, "confidence": CONFIDENCE,
            "base_capital_usd": base_summary.var_usd, "capital_usd": summary.var_usd,
            "base_es_usd": base_summary.es_usd, "es_usd": summary.es_usd,
            "change_usd": summary.var_usd - base_summary.var_usd,
            "es_change_usd": summary.es_usd - base_summary.es_usd,
            "diff_ci_lo_usd": var_low, "diff_ci_hi_usd": var_high,
            "es_diff_ci_lo_usd": es_low, "es_diff_ci_hi_usd": es_high,
            "noise": noise_label(var_low, var_high), "es_noise": noise_label(es_low, es_high),
        })
    output_dir = results_dir / "gaussian_stress"
    if results_dir.resolve() != ROOT / "results" and not output_dir.is_dir():
        output_dir = results_dir
    output_dir.mkdir(exist_ok=True)
    path = output_dir / "gaussian_paired_changes.csv"
    updated = pd.DataFrame(rows)
    if args.scenario and path.exists():
        prior = pd.read_csv(path)
        updated = pd.concat([prior[~prior.scenario.isin(scenarios)], updated], ignore_index=True)
    updated.to_csv(path, index=False)
    print(f"Saved {len(updated)} paired comparisons to {path}")


if __name__ == "__main__":
    main()
