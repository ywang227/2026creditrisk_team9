"""Shared interface for all three MF772 models: SA, Gaussian copula, Student-t copula.

Import everything from this package rather than from its modules, so that the
internal layout of core/ can change without touching part_a_sa/, part_b_gauss/
or part_c_t/:

    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

    from core import load_inputs, run_model, save_results

    universe, positions = load_inputs("data_v1")
    result = run_model(universe, positions, model="GAUSS", scenario="base",
                       n_sims=1_000_000, seed=772, recovery=0.40)
    save_results(result, "results")

For Student-t pass model="T" and nu (see part_c_t/README.md for reading nu).

What lives where:

- copula.py             the default-only engine, read in the order
                        inputs -> issuer losses -> defaults -> risk measures.
                        The Student-t model lives *inside* this module, as the
                        T branches of default_thresholds() and
                        draw_latent_variables(); do not start a second engine.
- sa.py                 the MAR22 standardised default risk charge (Part A):
                        JTD, maturity scaling, obligor netting, HBR, risk
                        weights, attribution, and the CDX look-through split.
- correlation_checks.py factor-model diagnostics: theoretical latent correlation,
                        loading summaries, model-vs-equity comparison, and the
                        2020 stress re-fit of the loadings.
"""
from .copula import (
    CONFIDENCE,
    DEFAULT_SEED,
    bootstrap_intervals,
    default_thresholds,
    draw_latent_variables,
    issuer_contributions,
    load_inputs,
    portfolio_losses,
    position_losses,
    prepare_issuers,
    run_model,
    save_results,
    scale_loadings,
    simulate_defaults,
    tail_weights,
    validate_inputs,
    var_es,
)
from .sa import (
    RW_BY_BAND,
    VALUATION_DATE,
    decompose_index,
    position_jtd,
    risk_weight,
    standardised_charge,
)
from .correlation_checks import (
    compare_equity_correlations,
    implied_correlation,
    loading_summary,
    stress_2020_loadings,
)

__all__ = [
    # Constants
    "CONFIDENCE",
    "DEFAULT_SEED",
    # Inputs and exposures
    "load_inputs",
    "validate_inputs",
    "position_losses",
    "prepare_issuers",
    # Default simulation
    "default_thresholds",
    "draw_latent_variables",
    "simulate_defaults",
    "portfolio_losses",
    # Risk measures
    "var_es",
    "tail_weights",
    "bootstrap_intervals",
    "issuer_contributions",
    # Scenarios, orchestration and output
    "scale_loadings",
    "run_model",
    "save_results",
    # Standardised approach (Part A)
    "VALUATION_DATE",
    "RW_BY_BAND",
    "risk_weight",
    "position_jtd",
    "standardised_charge",
    "decompose_index",
    # Factor-model diagnostics
    "implied_correlation",
    "loading_summary",
    "compare_equity_correlations",
    "stress_2020_loadings",
]
