"""Numerical checks for the Student-t branch of the engine, using fixed seeds.

Run: python part_c_t/validate_t.py
These checks test the simulation, not the economic accuracy of the inputs.

What is checked, in the order of part_c_t/README.md:
  1. PDs unchanged      simulated default frequencies still match pd_1y
  2. Gaussian limit     a very large nu reproduces the Gaussian VaR and ES
  3. Tail dependence    joint tail probabilities match the bivariate t computed
                        by quadrature, and the real book shows more joint defaults
  4. t-Vasicek          a uniform portfolio against a semi-analytic quantile
  5. End to end         a ten-name book, with additive issuer and block ES
The nu sweep itself is part_c_t/run_t.py --scenario sweep.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.stats import chi2, norm
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import (CONFIDENCE, DEFAULT_SEED, draw_latent_variables, implied_correlation,
                  load_inputs, portfolio_losses, prepare_issuers, run_model,
                  simulate_defaults, var_es)

# Gauss-Hermite nodes for expectations over the standard normal market factor.
HERMITE_NODES, HERMITE_WEIGHTS = np.polynomial.hermite_e.hermegauss(128)
HERMITE_WEIGHTS = HERMITE_WEIGHTS / np.sqrt(2 * np.pi)

# About the cross-sector (0.254) and same-sector (0.346) median implied latent
# correlation of the v1 loadings.
PAIR_CORRELATIONS = [0.25, 0.35]
PAIR_TAIL_LEVELS = [0.05, 0.01, 0.001]
TAIL_CONFIDENCES = [0.90, 0.95, 0.99, 0.995, 0.999, 0.9995, 0.9999]
DEFAULT_COUNTS = [1, 5, 10, 15, 20, 30, 40, 50, 75]


def read_nu(data_dir):
    """nu_estimate.csv is key/value, not a one-row table."""
    values = pd.read_csv(Path(data_dir) / "nu_estimate.csv", index_col=0).iloc[:, 0]
    return float(values.loc["nu_hat"])


def check_default_probabilities(issuers, n_sims, nu):
    """The t threshold is the t quantile of the PD, so the PD must survive."""
    defaults = simulate_defaults(issuers, n_sims=n_sims, seed=DEFAULT_SEED, model="T", nu=nu)
    target = issuers.pd_1y.to_numpy()
    simulated = defaults.mean(axis=0)
    standard_error = np.sqrt(target * (1 - target) / n_sims)
    z_score = np.divide(simulated - target, standard_error,
                        out=np.zeros_like(target), where=standard_error > 0)
    table = pd.DataFrame({
        "issuer_id": issuers.issuer_id, "target_pd": target,
        "simulated_pd": simulated, "mc_standard_error": standard_error,
        "z_score": z_score, "n_sims": n_sims, "nu": nu,
    })
    max_z = float(np.max(np.abs(z_score)))
    endpoints = (target == 0) | (target == 1)
    return table, max_z, bool(max_z <= 6.0 and np.all(simulated[endpoints] == target[endpoints]))


def check_latent_correlations(issuers, nu, n_sims=100_000):
    """Dividing a row by one positive scale must not change its correlation matrix."""
    normal_seed, scale_seed = np.random.SeedSequence(DEFAULT_SEED + 10).spawn(2)
    latent = draw_latent_variables(
        issuers, n_sims, np.random.default_rng(normal_seed),
        np.random.default_rng(scale_seed), "T", nu)
    simulated = np.corrcoef(latent, rowvar=False)
    target = implied_correlation(issuers).to_numpy()
    first, second = np.triu_indices(len(issuers), k=1)
    max_error = float(np.max(np.abs(simulated[first, second] - target[first, second])))
    return max_error, max_error <= 0.03


def simulate_book(issuers, in_book, n_sims, model, nu=None):
    """Losses and the number of defaulted book names per scenario."""
    defaults = simulate_defaults(issuers, n_sims, DEFAULT_SEED, model=model, nu=nu)
    losses = portfolio_losses(defaults, issuers.loss_if_default_usd.to_numpy())
    return losses, defaults[:, in_book].sum(axis=1)


def scale_expectation(function, nu):
    """E[function(s)] for the shared scale s = sqrt(W / nu), W ~ chi-square(nu).

    Substituting W = F^-1(u) turns it into an integral of a bounded function
    over (0, 1), which stays well behaved at any nu, however large.
    """
    value, _ = quad(lambda u: function(np.sqrt(chi2.ppf(u, nu) / nu)), 0, 1,
                    epsabs=0, epsrel=1e-10, limit=400)
    return value


def joint_tail_probability(level, rho, nu=None):
    """P(both of two names fall below their `level` quantile); nu=None is Gaussian.

    With X_i = sqrt(rho) M + sqrt(1-rho) e_i and one scale s = sqrt(W/nu) shared
    by the pair, a name is below its threshold c when X_i < c s. Given M and s
    the two events are independent, each with probability
        p(M, s) = Phi((c s - sqrt(rho) M) / sqrt(1 - rho)),
    so the joint probability is E[p(M, s)^2]: Gauss-Hermite over M, then a
    one-dimensional integral over the scale. Nothing here is simulated.
    """
    def given_scale(threshold_times_scale):
        p = norm.cdf((threshold_times_scale - np.sqrt(rho) * HERMITE_NODES) / np.sqrt(1 - rho))
        return float(HERMITE_WEIGHTS @ (p * p))
    if nu is None:
        return given_scale(norm.ppf(level))
    threshold = student_t.ppf(level, nu)
    return scale_expectation(lambda s: given_scale(threshold * s), nu)


def tail_dependence_coefficient(rho, nu):
    """Limit of P(name 2 in its tail | name 1 in its tail); zero for Gaussian."""
    return 2 * student_t.cdf(-np.sqrt((nu + 1) * (1 - rho) / (1 + rho)), nu + 1)


def check_pair_tail_dependence(nu, n_sims=4_000_000):
    """Simulated joint tail frequency of a two-name book against the quadrature value."""
    rows = []
    for index, rho in enumerate(PAIR_CORRELATIONS):
        pair = pd.DataFrame({"issuer_id": ["P1", "P2"], "sector": "ONE",
                             "pd_1y": 0.01, "a": np.sqrt(rho), "b": 0.0})
        normal_seed, scale_seed = np.random.SeedSequence(DEFAULT_SEED + 30 + index).spawn(2)
        latent = draw_latent_variables(pair, n_sims, np.random.default_rng(normal_seed),
                                       np.random.default_rng(scale_seed), "T", nu)
        for level in PAIR_TAIL_LEVELS:
            simulated = float((latent < student_t.ppf(level, nu)).all(axis=1).mean())
            analytic = joint_tail_probability(level, rho, nu)
            gaussian = joint_tail_probability(level, rho)
            standard_error = np.sqrt(analytic * (1 - analytic) / n_sims)
            rows.append({
                "rho": rho, "tail_level": level, "nu": nu,
                "t_joint_analytic": analytic, "t_joint_simulated": simulated,
                "z_score": (simulated - analytic) / standard_error,
                "gauss_joint_analytic": gaussian,
                "t_conditional": analytic / level, "gauss_conditional": gaussian / level,
                "t_over_gauss": analytic / gaussian,
                "tail_dependence_limit": tail_dependence_coefficient(rho, nu),
                "n_sims": n_sims,
            })
    table = pd.DataFrame(rows)
    max_z = float(table.z_score.abs().max())
    return table, max_z, max_z <= 4.0


def t_vasicek_quantile(pd_1y, rho, nu, confidence):
    """Large-pool default-rate quantile under a one-factor t copula.

    Given the market factor M and the scale s = sqrt(W/nu), the default rate of
    an infinitely fine uniform pool is p(M, s) as in joint_tail_probability().
    It is below x exactly when M >= (c s - sqrt(1-rho) Phi^-1(x)) / sqrt(rho), so
        P(rate <= x) = E_W[ Phi((sqrt(1-rho) Phi^-1(x) - c s) / sqrt(rho)) ],
    a one-dimensional integral that is inverted numerically. At nu = infinity
    s = 1 and this is the Vasicek formula used in part_b_gauss/validate_gauss.py.
    """
    threshold = student_t.ppf(pd_1y, nu)

    def rate_cdf(x):
        z = norm.ppf(x)
        return scale_expectation(lambda s: norm.cdf(
            (np.sqrt(1 - rho) * z - threshold * s) / np.sqrt(rho)), nu)
    return brentq(lambda x: rate_cdf(x) - confidence, 1e-10, 1 - 1e-10, xtol=1e-12)


def check_t_vasicek(nu, n_sims=150_000, n_names=1_000):
    """The same uniform pool as Part B's Vasicek check, now with a t copula."""
    pd_1y, rho, lgd = 0.01, 0.20, 0.60
    analytical = lgd * t_vasicek_quantile(pd_1y, rho, nu, CONFIDENCE)
    threshold = student_t.ppf(pd_1y, nu)
    # Asymptotic pool: simulate M and W directly, with no engine involved.
    rng = np.random.default_rng(DEFAULT_SEED + 40)
    market = rng.standard_normal(n_sims)
    scale = np.sqrt(rng.chisquare(nu, n_sims) / nu)
    conditional_pd = norm.cdf((threshold * scale - np.sqrt(rho) * market) / np.sqrt(1 - rho))
    asymptotic_var, _ = var_es(lgd * conditional_pd)
    # Finite pool: 1,000 names through the engine's own latent draw.
    homogeneous = pd.DataFrame({
        "issuer_id": [f"V{i:04d}" for i in range(n_names)],
        "sector": "ONE", "pd_1y": pd_1y, "a": np.sqrt(rho), "b": 0.0,
    })
    normal_seed, scale_seed = np.random.SeedSequence(DEFAULT_SEED + 41).spawn(2)
    normal_rng, scale_rng = np.random.default_rng(normal_seed), np.random.default_rng(scale_seed)
    finite_losses = np.empty(n_sims)
    for start in range(0, n_sims, 1_000):
        end = min(start + 1_000, n_sims)
        latent = draw_latent_variables(homogeneous, end - start, normal_rng, scale_rng, "T", nu)
        finite_losses[start:end] = lgd * (latent < threshold).mean(axis=1)
    finite_var, _ = var_es(finite_losses)
    gaussian = lgd * norm.cdf(
        (norm.ppf(pd_1y) + np.sqrt(rho) * norm.ppf(CONFIDENCE)) / np.sqrt(1 - rho))
    note = f"uniform pool, PD 1%, rho 0.20, LGD 60%; Gaussian Vasicek gives {gaussian:.4f}"
    return [
        {"check": "t_vasicek_asymptotic_var", "observed": asymptotic_var,
         "target": analytical, "tolerance": 0.012,
         "passed": abs(asymptotic_var - analytical) <= 0.012, "note": note},
        {"check": "t_vasicek_finite_var", "observed": finite_var,
         "target": analytical, "tolerance": 0.015,
         "passed": abs(finite_var - analytical) <= 0.015, "note": note},
    ]


def check_ten_name_book(universe, positions, nu):
    """End-to-end smoke check, including additive issuer and block ES."""
    names = sorted(positions.issuer_id.unique())[:10]
    small_u = universe[universe.issuer_id.isin(names)].copy()
    small_p = positions[positions.issuer_id.isin(names)].copy()
    result = run_model(small_u, small_p, scenario="test_10_names", model="T", nu=nu,
                       n_sims=20_000, n_bootstrap=40)
    summary = result["summary"]
    issuer_error = abs(result["issuers"].contribution_usd.sum() - summary["es_usd"])
    block_error = abs(result["blocks"].contribution_usd.sum() - summary["es_usd"])
    passed = (np.isfinite(summary["capital_usd"]) and summary["es_usd"] >= summary["var_usd"]
              and issuer_error < 0.01 and block_error < 0.01)
    return {"check": "ten_name_smoke_and_es_allocation", "observed": max(issuer_error, block_error),
            "target": 0.0, "tolerance": 0.01, "passed": bool(passed),
            "note": "issuer and block ES contributions add up to ES"}


def tail_profile(gauss_losses, t_losses):
    """VaR and ES of the two models at a ladder of confidence levels."""
    rows = []
    for confidence in TAIL_CONFIDENCES:
        gauss_var, gauss_es = var_es(gauss_losses, confidence)
        t_var, t_es = var_es(t_losses, confidence)
        rows.append({"confidence": confidence, "tail_scenarios": (1 - confidence) * len(t_losses),
                     "gauss_var_usd": gauss_var, "t_var_usd": t_var,
                     "var_ratio": t_var / gauss_var,
                     "gauss_es_usd": gauss_es, "t_es_usd": t_es, "es_ratio": t_es / gauss_es})
    return pd.DataFrame(rows)


def default_count_profile(gauss_counts, t_counts):
    """How often at least k book names default in the same year."""
    rows = []
    for k in DEFAULT_COUNTS:
        gauss, student = float((gauss_counts >= k).mean()), float((t_counts >= k).mean())
        rows.append({"at_least": k, "gauss_probability": gauss, "t_probability": student,
                     "t_over_gauss": student / gauss if gauss > 0 else np.nan})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data_v1")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--n-sims", type=int, default=200_000,
                        help="Real-universe simulations for the PD check (default 200000)")
    parser.add_argument("--tail-n-sims", type=int, default=1_000_000,
                        help="Simulations for the Gaussian-limit and tail comparisons")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    universe, positions = load_inputs(args.data_dir)
    issuers = prepare_issuers(universe, positions)
    nu = read_nu(args.data_dir)
    checks = []

    # 1. PDs unchanged, and the correlation structure with them.
    pd_table, max_z, pd_passed = check_default_probabilities(issuers, args.n_sims, nu)
    pd_table.to_csv(args.output_dir / "validation_T_pd.csv", index=False)
    checks.append({"check": "marginal_pd_max_abs_z", "observed": max_z, "target": 0.0,
                   "tolerance": 6.0, "passed": pd_passed,
                   "note": f"225 issuers at nu {nu:.3f}, {args.n_sims:,} scenarios"})
    max_gap, corr_passed = check_latent_correlations(issuers, nu)
    checks.append({"check": "latent_correlation_max_abs_error", "observed": max_gap,
                   "target": 0.0, "tolerance": 0.03, "passed": corr_passed,
                   "note": "the shared scale leaves the latent correlation matrix unchanged"})

    # 2. A very large nu must give back the Gaussian model, scenario by scenario.
    in_book = issuers.issuer_id.isin(positions.issuer_id).to_numpy()
    gauss_losses, gauss_counts = simulate_book(issuers, in_book, args.tail_n_sims, "GAUSS")
    gauss_var, gauss_es = var_es(gauss_losses)
    for limit_nu, tolerance in [(1e3, 0.02), (1e6, 0.005)]:
        limit_losses, _ = simulate_book(issuers, in_book, args.tail_n_sims, "T", limit_nu)
        limit_var, limit_es = var_es(limit_losses)
        for name, observed, target in [("var", limit_var, gauss_var), ("es", limit_es, gauss_es)]:
            checks.append({
                "check": f"gaussian_limit_{name}_nu_{limit_nu:.0e}".replace("+0", ""),
                "observed": observed, "target": target, "tolerance": tolerance * target,
                "passed": abs(observed - target) <= tolerance * target,
                "note": f"T at nu {limit_nu:,.0f} against GAUSS, same seed, "
                        f"{args.tail_n_sims:,} scenarios, within {tolerance:.1%}"})
        del limit_losses

    # 3. Tail dependence: quadrature on a pair, then the real book.
    pairs, max_pair_z, pairs_passed = check_pair_tail_dependence(nu)
    pairs.to_csv(args.output_dir / "validation_T_tail_dependence.csv", index=False)
    checks.append({"check": "pair_joint_tail_max_abs_z", "observed": max_pair_z, "target": 0.0,
                   "tolerance": 4.0, "passed": pairs_passed,
                   "note": "simulated against the bivariate t joint tail probability "
                           "by quadrature"})
    t_losses, t_counts = simulate_book(issuers, in_book, args.tail_n_sims, "T", nu)
    t_var, t_es = var_es(t_losses)
    profile = tail_profile(gauss_losses, t_losses)
    profile.to_csv(args.output_dir / "tail_profile_base.csv", index=False)
    counts = default_count_profile(gauss_counts, t_counts)
    counts.to_csv(args.output_dir / "default_counts_base.csv", index=False)
    checks.append({"check": "es_over_var_t_exceeds_gaussian", "observed": t_es / t_var,
                   "target": gauss_es / gauss_var, "tolerance": np.nan,
                   "passed": t_es / t_var > gauss_es / gauss_var,
                   "note": "passes when observed > target: a fatter tail beyond the 99.9% point"})
    many = 20
    checks.append({"check": f"p_at_least_{many}_book_defaults_t_exceeds_gaussian",
                   "observed": float((t_counts >= many).mean()),
                   "target": float((gauss_counts >= many).mean()), "tolerance": np.nan,
                   "passed": (t_counts >= many).mean() > (gauss_counts >= many).mean(),
                   "note": "passes when observed > target: same PDs, more joint defaults"})
    checks.append({"check": "mean_loss_matches_gaussian", "observed": float(t_losses.mean()),
                   "target": float(gauss_losses.mean()),
                   "tolerance": 0.02 * float(gauss_losses.mean()),
                   "passed": abs(t_losses.mean() - gauss_losses.mean())
                   <= 0.02 * gauss_losses.mean(),
                   "note": "expected loss depends on the PDs only, not on the copula"})

    # 4 and 5. Semi-analytic uniform pool and the end-to-end smoke run.
    checks.extend(check_t_vasicek(nu))
    checks.append(check_ten_name_book(universe, positions, nu))

    table = pd.DataFrame(checks)
    table.to_csv(args.output_dir / "validation_T_checks.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_colwidth", 70):
        print(table.to_string(index=False))
        print("\nJoint tail probability of a pair, t against Gaussian")
        print(pairs.drop(columns=["nu", "n_sims"]).to_string(index=False))
        print("\nTail profile of the base book (USD)")
        print(profile.to_string(index=False))
        print("\nP(at least k book names default)")
        print(counts.to_string(index=False))
    raise SystemExit(0 if table.passed.all() else 1)


if __name__ == "__main__":
    main()
