"""Shared default-only copula engine for the MF772 project.

Read this file in order: inputs -> issuer losses -> defaults -> risk measures.
Gaussian and Student-t differ only in default_thresholds() and
draw_latent_variables(); everything downstream is shared.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.stats import t as student_t

DEFAULT_SEED = 772
CONFIDENCE = 0.999


def validate_inputs(universe, positions):
    """Fail early instead of silently dropping an issuer or a bad position."""
    required_u = ["issuer_id", "sector", "pd_1y", "a", "b"]
    required_p = ["position_id", "issuer_id", "instrument", "direction",
                  "notional_usd", "notional_signed_usd", "pnl_usd", "block"]
    for name, frame, columns in [("universe", universe, required_u),
                                  ("positions", positions, required_p)]:
        missing = set(columns) - set(frame.columns)
        if missing:
            raise ValueError(f"{name}: missing columns {sorted(missing)}")
        if frame.empty or frame[columns].isna().any().any():
            raise ValueError(f"{name}: empty table or missing required values")
    if universe.issuer_id.duplicated().any():
        raise ValueError("universe: issuer_id must be unique")
    if positions.position_id.duplicated().any():
        raise ValueError("positions: position_id must be unique")
    unknown = set(positions.issuer_id) - set(universe.issuer_id)
    if unknown:
        raise ValueError(f"Unknown issuers: {sorted(unknown)}")
    for frame, columns in [(universe, ["pd_1y", "a", "b"]),
                           (positions, ["notional_usd", "notional_signed_usd", "pnl_usd"])]:
        if not np.isfinite(frame[columns].to_numpy(dtype=float)).all():
            raise ValueError("Model inputs must be finite numbers")
    if not universe.pd_1y.between(0, 1).all():
        raise ValueError("PD must lie between zero and one")
    if (universe.a ** 2 + universe.b ** 2 > 1).any():
        raise ValueError("a^2 + b^2 cannot exceed one")
    if not positions.instrument.isin(["BOND", "CDS"]).all():
        raise ValueError("Split index hedges into issuer CDS positions first")
    if not positions.direction.isin(["LONG", "SHORT"]).all():
        raise ValueError("direction must be LONG or SHORT")
    if (positions.notional_usd <= 0).any():
        raise ValueError("notional_usd must be positive")
    signed = np.where(positions.direction == "LONG", 1, -1) * positions.notional_usd
    if not np.allclose(signed, positions.notional_signed_usd, rtol=0, atol=0.01):
        raise ValueError("Signed notional disagrees with direction")


def load_inputs(data_dir):
    """Use published v1 CSVs; portfolio.csv is the project's position file."""
    data_dir = Path(data_dir)
    universe = pd.read_csv(data_dir / "universe.csv")
    positions = pd.read_csv(data_dir / "portfolio.csv")
    validate_inputs(universe, positions)
    return universe, positions


def position_losses(positions, recovery=0.40):
    """Change from today's clean value to default settlement, in USD.

    LONG loses on default, SHORT gains. P&L is today's mark minus par for
    bonds, and today's value to the holder for CDS. Do not floor hedges at zero.
    """
    if not np.isfinite(recovery) or not 0 <= recovery <= 1:
        raise ValueError("recovery must lie between zero and one")
    return (1 - recovery) * positions.notional_signed_usd + positions.pnl_usd


def prepare_issuers(universe, positions, recovery=0.40):
    """Net all positions of an issuer before applying its one default event."""
    validate_inputs(universe, positions)
    losses = position_losses(positions, recovery).groupby(positions.issuer_id).sum()
    # Keep the full universe and a fixed order for common random numbers.
    issuers = universe.sort_values("issuer_id").reset_index(drop=True).copy()
    issuers["loss_if_default_usd"] = issuers.issuer_id.map(losses).fillna(0.0)
    return issuers


def check_model(model, nu):
    """GAUSS takes no nu; T needs a finite positive nu (degrees of freedom)."""
    if model == "GAUSS":
        if nu is not None:
            raise ValueError("nu is only meaningful for the T model")
    elif model == "T":
        if (nu is None or isinstance(nu, bool) or not isinstance(nu, (int, float, np.number))
                or not np.isfinite(nu) or nu <= 0):
            raise ValueError("model=T needs a finite positive nu")
    else:
        raise ValueError("model must be GAUSS or T")


def default_thresholds(pd_1y, model="GAUSS", nu=None):
    """Quantile of the latent margin at each PD, so the target PDs are unchanged.

    The Gaussian latent has standard normal margins; the Student-t latent has
    t_nu margins, so its threshold is the t_nu quantile of the same PD.
    """
    check_model(model, nu)
    if model == "GAUSS":
        return norm.ppf(pd_1y)
    return student_t.ppf(pd_1y, df=nu)


def draw_latent_variables(issuers, size, normal_rng, scale_rng, model="GAUSS", nu=None):
    """One market factor, one factor per sector, one residual per issuer.

    For T, divide each *whole scenario row* by sqrt(chi2(nu) / nu), using
    scale_rng. The same scale must apply to every issuer in that row: that
    shared draw is the normal variance mixture which makes the row multivariate
    t. A separate draw per issuer would still give every name a t margin, but
    with no shared shock there is no tail dependence, and joint defaults come
    out even rarer than under the Gaussian copula.

    The Gaussian part consumes normal_rng exactly as model=GAUSS does, so at a
    given seed both models start from the same correlated normals.
    """
    check_model(model, nu)
    sector_codes, sectors = pd.factorize(issuers.sector, sort=True)
    n_issuers = len(issuers)
    # One row per scenario makes the normal stream independent of batch size.
    draws = normal_rng.standard_normal((size, 1 + len(sectors) + n_issuers))
    market = draws[:, :1]
    sector = draws[:, 1:1 + len(sectors)][:, sector_codes]
    residual = draws[:, 1 + len(sectors):]
    a, b = issuers.a.to_numpy(), issuers.b.to_numpy()
    residual_loading = np.sqrt(np.maximum(0, 1 - a * a - b * b))
    latent = market * a + sector * b + residual * residual_loading
    if model == "T":
        # size=(size, 1): one chi-square per scenario row, broadcast over issuers.
        scale = np.sqrt(scale_rng.chisquare(nu, size=(size, 1)) / nu)
        latent = latent / scale
    return latent


def simulate_defaults(issuers, n_sims=1_000_000, seed=DEFAULT_SEED,
                      batch_size=10_000, model="GAUSS", nu=None):
    """Return a bool matrix: row=scenario, column=issuer, True=default."""
    if not isinstance(n_sims, (int, np.integer)) or n_sims < 1:
        raise ValueError("n_sims must be a positive integer")
    if not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    thresholds = default_thresholds(issuers.pd_1y.to_numpy(), model, nu)
    normal_seed, scale_seed = np.random.SeedSequence(seed).spawn(2)
    normal_rng = np.random.default_rng(normal_seed)
    scale_rng = np.random.default_rng(scale_seed)
    defaults = np.empty((n_sims, len(issuers)), dtype=bool)
    for start in range(0, n_sims, batch_size):
        end = min(start + batch_size, n_sims)
        latent = draw_latent_variables(issuers, end - start, normal_rng, scale_rng, model, nu)
        defaults[start:end] = latent < thresholds
    return defaults


def portfolio_losses(defaults, issuer_losses, batch_size=10_000):
    """Batch the multiplication so bool-to-float conversion stays small."""
    losses = np.empty(len(defaults))
    for start in range(0, len(defaults), batch_size):
        end = min(start + batch_size, len(defaults))
        losses[start:end] = defaults[start:end] @ issuer_losses
    return losses


def var_es(losses, confidence=CONFIDENCE):
    """Empirical inverse-CDF VaR and exact upper-tail-mass ES.

    ES averages the worst (1-confidence)*N observations with a fractional
    boundary observation when necessary. This handles discrete loss ties.
    """
    losses = np.asarray(losses, dtype=float)
    if losses.ndim != 1 or len(losses) == 0 or not np.isfinite(losses).all():
        raise ValueError("losses must be a nonempty finite vector")
    if not 0 < confidence < 1:
        raise ValueError("confidence must lie strictly between zero and one")
    tail_mass = (1 - confidence) * len(losses)
    # Remove floating point noise at integer tail sizes, e.g. 1000.000000000001.
    if abs(tail_mass - round(tail_mass)) < 1e-9:
        tail_mass = float(round(tail_mass))
    whole = int(np.floor(tail_mass))
    fraction = tail_mass - whole
    var_index = int(np.ceil(confidence * len(losses))) - 1
    boundary_index = max(0, len(losses) - whole - 1)
    ordered = np.partition(losses, [var_index, boundary_index])
    var = float(ordered[var_index])
    tail_sum = ordered[len(losses) - whole:].sum() if whole else 0.0
    if fraction:
        tail_sum += fraction * ordered[boundary_index]
    return var, float(tail_sum / tail_mass)


def tail_weights(losses, confidence=CONFIDENCE):
    """Equal weights for tied boundary scenarios, summing to one."""
    tail_mass = (1 - confidence) * len(losses)
    boundary = np.partition(losses, len(losses) - int(np.ceil(tail_mass)))[
        len(losses) - int(np.ceil(tail_mass))]
    above = losses > boundary
    tied = losses == boundary
    weights = above.astype(float)
    weights[tied] = (tail_mass - above.sum()) / tied.sum()
    return weights / tail_mass


def bootstrap_intervals(losses, confidence=CONFIDENCE, n_bootstrap=200, seed=DEFAULT_SEED + 1):
    """Percentile 95% Monte Carlo intervals, conditional on fixed inputs.

    Repeated loss values are compressed first. Multinomial counts give exactly
    the ordinary nonparametric bootstrap without sorting a million rows 200 times.
    """
    if n_bootstrap < 2:
        raise ValueError("Use at least two bootstrap replications")
    values, counts = np.unique(losses, return_counts=True)
    n = len(losses)
    rng = np.random.default_rng(seed)
    estimates = np.empty((n_bootstrap, 2))
    tail_mass = (1 - confidence) * n
    for k in range(n_bootstrap):
        sampled_counts = rng.multinomial(n, counts / n)
        cumulative = np.cumsum(sampled_counts)
        var_index = np.searchsorted(cumulative, np.ceil(confidence * n), side="left")
        # How much of each ordered loss atom lies in the upper tail?
        higher_counts = n - cumulative
        tail_counts = np.clip(tail_mass - higher_counts, 0, sampled_counts)
        estimates[k] = values[var_index], np.dot(values, tail_counts) / tail_mass
    bounds = np.quantile(estimates, [0.025, 0.975], axis=0)
    return {"ci_lo_usd": bounds[0, 0], "ci_hi_usd": bounds[1, 0],
            "es_ci_lo_usd": bounds[0, 1], "es_ci_hi_usd": bounds[1, 1]}


def issuer_contributions(defaults, losses, issuers, confidence=CONFIDENCE):
    """ES allocation and leave-one-issuer-out VaR, which are different measures."""
    weights = tail_weights(losses, confidence)
    tail = weights > 0
    result = issuers[["issuer_id", "sector", "pd_1y", "loss_if_default_usd"]].copy()
    conditional_pd = weights[tail] @ defaults[tail].astype(float)
    result["contribution_usd"] = conditional_pd * issuers.loss_if_default_usd
    base_var, _ = var_es(losses, confidence)
    increments = []
    for column, exposure in enumerate(issuers.loss_if_default_usd):
        if exposure == 0:
            increments.append(0.0)
        else:
            removed_var, _ = var_es(losses - defaults[:, column] * exposure, confidence)
            increments.append(base_var - removed_var)
    result["incremental_var_usd"] = increments
    result["simulated_pd"] = defaults.mean(axis=0)
    result["pd_mc_se"] = np.sqrt(issuers.pd_1y * (1 - issuers.pd_1y) / len(defaults))
    return result


def run_model(universe, positions, scenario="base", model="GAUSS", nu=None,
              recovery=0.40, n_sims=1_000_000, seed=DEFAULT_SEED,
              confidence=CONFIDENCE, n_bootstrap=200, batch_size=10_000):
    """Public interface for both copulas: model="GAUSS", or model="T" with nu."""
    issuers = prepare_issuers(universe, positions, recovery)
    defaults = simulate_defaults(issuers, n_sims, seed, batch_size, model, nu)
    losses = portfolio_losses(defaults, issuers.loss_if_default_usd.to_numpy(), batch_size)
    var, es = var_es(losses, confidence)
    summary = {"model": model, "scenario": scenario, "capital_usd": var,
               "var_usd": var, "es_usd": es, "recovery": recovery,
               "confidence": confidence, "n_sims": n_sims, "seed": seed,
               "n_bootstrap": n_bootstrap, "nu": nu,
               "mean_loss_usd": float(losses.mean()),
               "target_mean_loss_usd": float(issuers.pd_1y @ issuers.loss_if_default_usd)}
    summary.update(bootstrap_intervals(losses, confidence, n_bootstrap, seed + 1))
    contributions = issuer_contributions(defaults, losses, issuers, confidence)
    # Block contributions use the same portfolio tail as issuer ES allocation.
    weights = tail_weights(losses, confidence)
    conditional_pd = pd.Series(weights[weights > 0] @ defaults[weights > 0].astype(float),
                               index=issuers.issuer_id)
    blocks = positions[["block", "issuer_id"]].copy()
    blocks["contribution_usd"] = (position_losses(positions, recovery)
                                  * positions.issuer_id.map(conditional_pd))
    blocks = blocks.groupby("block", as_index=False).contribution_usd.sum()
    return {"summary": summary, "issuers": contributions, "blocks": blocks, "losses": losses}


def save_results(result, output_dir):
    """Use separate rectangular CSVs for summary, issuers and blocks."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    info = result["summary"]
    stem = f"results_{info['model']}_{info['scenario']}"
    pd.DataFrame([info]).to_csv(output_dir / f"{stem}.csv", index=False)
    result["issuers"].to_csv(output_dir / f"{stem}_issuers.csv", index=False)
    result["blocks"].to_csv(output_dir / f"{stem}_blocks.csv", index=False)


def scale_loadings(universe, multiplier, variance_cap=0.95):
    """Scale a and b together, preserving their ratio when the cap is hit."""
    if not np.isfinite(multiplier) or multiplier < 0 or not 0 < variance_cap < 1:
        raise ValueError("Invalid loading multiplier or variance cap")
    changed = universe.copy()
    a, b = universe.a * multiplier, universe.b * multiplier
    variance = a * a + b * b
    scale = np.sqrt(variance_cap / variance.clip(lower=variance_cap))
    changed["a"], changed["b"] = a * scale, b * scale
    changed["sys_var"] = changed.a ** 2 + changed.b ** 2
    return changed
