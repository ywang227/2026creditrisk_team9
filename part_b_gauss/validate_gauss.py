"""Numerical checks for the Gaussian engine, using fixed random seeds.

Run: python part_b_gauss/validate_gauss.py
These checks test the simulation, not the economic accuracy of the inputs.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import (CONFIDENCE, DEFAULT_SEED, draw_latent_variables, implied_correlation,
                  load_inputs, prepare_issuers, run_model, simulate_defaults, var_es)


def check_default_probabilities(issuers, n_sims):
    """Report all PD errors; six standard errors is a generous joint check."""
    defaults = simulate_defaults(issuers, n_sims=n_sims, seed=DEFAULT_SEED)
    target = issuers.pd_1y.to_numpy()
    simulated = defaults.mean(axis=0)
    standard_error = np.sqrt(target * (1 - target) / n_sims)
    z_score = np.divide(simulated - target, standard_error,
                        out=np.zeros_like(target), where=standard_error > 0)
    table = pd.DataFrame({
        "issuer_id": issuers.issuer_id, "target_pd": target,
        "simulated_pd": simulated, "mc_standard_error": standard_error,
        "z_score": z_score, "n_sims": n_sims,
    })
    # A separate 95% requirement for every name would create false failures.
    max_z = float(np.max(np.abs(z_score)))
    exact_endpoints = np.all(simulated[(target == 0) | (target == 1)]
                             == target[(target == 0) | (target == 1)])
    return table, max_z, bool(max_z <= 6.0 and exact_endpoints)


def check_latent_correlations(issuers, n_sims=50_000):
    """Compare latent correlations, rather than rare-event default correlations."""
    normal_seed, scale_seed = np.random.SeedSequence(DEFAULT_SEED + 10).spawn(2)
    latent = draw_latent_variables(
        issuers, n_sims, np.random.default_rng(normal_seed),
        np.random.default_rng(scale_seed))
    simulated = np.corrcoef(latent, rowvar=False)
    target = implied_correlation(issuers).to_numpy()
    first, second = np.triu_indices(len(issuers), k=1)
    table = pd.DataFrame({
        "issuer_id_1": issuers.issuer_id.to_numpy()[first],
        "issuer_id_2": issuers.issuer_id.to_numpy()[second],
        "same_sector": issuers.sector.to_numpy()[first] == issuers.sector.to_numpy()[second],
        "target_correlation": target[first, second],
        "simulated_correlation": simulated[first, second],
        "difference": simulated[first, second] - target[first, second],
        "n_sims": n_sims,
    })
    max_error = float(np.max(np.abs(table.difference)))
    return table, max_error, max_error <= 0.03


def check_vasicek(n_sims=150_000, n_names=1_000):
    """Compare the asymptotic formula and a finite, equally weighted book.

    With b=0 and a=sqrt(rho), conditional PD given market M is
    Phi((Phi^-1(PD) - sqrt(rho)*M) / sqrt(1-rho)). The analytical VaR
    replaces M by its lower 0.1% quantile. Finite granularity adds noise.
    """
    pd_1y, rho, lgd = 0.01, 0.20, 0.60
    analytical = lgd * norm.cdf(
        (norm.ppf(pd_1y) + np.sqrt(rho) * norm.ppf(CONFIDENCE)) / np.sqrt(1 - rho))
    rng = np.random.default_rng(DEFAULT_SEED + 20)
    market = rng.standard_normal(n_sims)
    conditional_pd = norm.cdf(
        (norm.ppf(pd_1y) - np.sqrt(rho) * market) / np.sqrt(1 - rho))
    asymptotic_var, _ = var_es(lgd * conditional_pd)

    homogeneous = pd.DataFrame({
        "issuer_id": [f"V{i:04d}" for i in range(n_names)],
        "sector": "ONE", "pd_1y": pd_1y, "a": np.sqrt(rho), "b": 0.0,
    })
    normal_seed, scale_seed = np.random.SeedSequence(DEFAULT_SEED + 21).spawn(2)
    normal_rng, scale_rng = np.random.default_rng(normal_seed), np.random.default_rng(scale_seed)
    finite_losses = np.empty(n_sims)
    for start in range(0, n_sims, 1_000):
        end = min(start + 1_000, n_sims)
        latent = draw_latent_variables(homogeneous, end - start, normal_rng, scale_rng)
        finite_losses[start:end] = lgd * (latent < norm.ppf(pd_1y)).mean(axis=1)
    finite_var, _ = var_es(finite_losses)
    return [
        {"check": "vasicek_asymptotic_var", "observed": asymptotic_var,
         "target": analytical, "tolerance": 0.012,
         "passed": abs(asymptotic_var - analytical) <= 0.012},
        {"check": "vasicek_finite_var", "observed": finite_var,
         "target": analytical, "tolerance": 0.015,
         "passed": abs(finite_var - analytical) <= 0.015},
    ]


def check_ten_name_book(universe, positions):
    """End-to-end smoke check, including additive issuer and block ES."""
    names = sorted(positions.issuer_id.unique())[:10]
    small_u = universe[universe.issuer_id.isin(names)].copy()
    small_p = positions[positions.issuer_id.isin(names)].copy()
    result = run_model(small_u, small_p, scenario="test_10_names",
                       n_sims=20_000, n_bootstrap=40)
    summary = result["summary"]
    issuer_error = abs(result["issuers"].contribution_usd.sum() - summary["es_usd"])
    block_error = abs(result["blocks"].contribution_usd.sum() - summary["es_usd"])
    passed = (np.isfinite(summary["capital_usd"]) and summary["es_usd"] >= summary["var_usd"]
              and issuer_error < 0.01 and block_error < 0.01)
    return {"check": "ten_name_smoke_and_es_allocation", "observed": max(issuer_error, block_error),
            "target": 0.0, "tolerance": 0.01, "passed": bool(passed)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data_v1")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--n-sims", type=int, default=200_000,
                        help="Number of real-universe PD simulations (default 200000)")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    universe, positions = load_inputs(args.data_dir)
    issuers = prepare_issuers(universe, positions)
    pd_table, max_z, pd_passed = check_default_probabilities(issuers, args.n_sims)
    pd_table.to_csv(args.output_dir / "validation_pd.csv", index=False)
    correlations, max_gap, corr_passed = check_latent_correlations(issuers)
    correlations.to_csv(args.output_dir / "validation_latent_correlation.csv", index=False)
    checks = [
        {"check": "marginal_pd_max_abs_z", "observed": max_z,
         "target": 0.0, "tolerance": 6.0, "passed": pd_passed},
        {"check": "latent_correlation_max_abs_error", "observed": max_gap,
         "target": 0.0, "tolerance": 0.03, "passed": corr_passed},
    ]
    checks.extend(check_vasicek())
    checks.append(check_ten_name_book(universe, positions))
    table = pd.DataFrame(checks)
    table.to_csv(args.output_dir / "validation_checks.csv", index=False)
    print(table.to_string(index=False))
    raise SystemExit(0 if table.passed.all() else 1)


if __name__ == "__main__":
    main()
