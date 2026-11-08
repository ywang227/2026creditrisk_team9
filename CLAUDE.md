# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

MF772 (BU credit-risk course) group project, Pair B deliverable: a **default-only Gaussian
copula** credit-risk engine over a 115-position / 105-issuer corporate book drawn from
CDX.NA.IG/HY series 47. Computes one-year 99.9% VaR and ES, bootstrap confidence intervals,
issuer/block ES attribution, incremental VaR, sensitivity scenarios, and numerical validation.

Not a git repo; no build system, packaging, or linter — plain top-level Python modules run as
scripts. Project prose (`README.md`, `data_v1/README.md`, `docs/*.pdf`) is in Chinese; code and
docstrings are in English. Keep that split.

## Environment caveat

The published results were produced on Windows with Python 3.13.9 / NumPy 2.4.1 / pandas 3.0.0 /
SciPy 1.17.0 (see `results/run_environment.json`, which also pins input SHA-256 hashes). The only
interpreter on this machine is Python 3.9 **without pandas/numpy/scipy installed**, so nothing
here runs until deps are installed (`python -m pip install -r requirements.txt`). Do not report a
`ModuleNotFoundError` as a code defect.

## Commands

```bash
python -m pip install -r requirements.txt           # add -r requirements-notebook.txt for Jupyter

python run_gaussian.py                              # base scenario, 1,000,000 sims, seed 772
python run_gaussian.py --scenario all               # base, lgd75, load_up25, load_down25, load_2020
python run_gaussian.py --n-sims 20000 --n-bootstrap 30 --output-dir results/smoke   # fast smoke run
python validate_gaussian.py                         # 5 numerical checks; exits 1 if any fail
python -m unittest discover -s tests -v             # 14 unit tests
python -m unittest tests.test_copula.TailTests.test_discrete_var_and_fractional_tail_mass  # single test
```

Other `run_gaussian.py` flags: `--data-dir`, `--positions` (alternative position CSV for
concentration/hedge experiments), `--output-dir`, `--seed`, `--batch-size`. Reruns overwrite
same-named files in `results/`. Only `--scenario base` writes the convergence/top-issuer plots.
`load_2020` requires `data_v1/inputs/equity_weekly.csv`.

A full 5-scenario run is ~5 × 1M sims × 225 issuers; use the smoke flags while iterating and only
do the 1M run when producing reportable numbers.

## Architecture

The pipeline is **inputs → issuer losses → default simulation → risk measures → CSV**, and
`copula.py` is written to be read in that order.

- **`copula.py`** — the whole engine, consumed by every other module and the designated public
  interface for teammates (`load_inputs` → `run_model` → `save_results`; `run_model` returns
  `{"summary": dict, "issuers": DataFrame, "blocks": DataFrame, "losses": ndarray}`).
  `validate_inputs()` is the gate: it fails loudly rather than silently dropping issuers, and is
  re-run inside `prepare_issuers()`.
- **`run_gaussian.py`** — CLI orchestration only: scenario construction (recovery override or
  `scale_loadings`/`stress_2020_loadings`), per-scenario `run_model` calls, convergence table,
  matplotlib plots (Agg backend), combined `gaussian_summary.csv`.
- **`correlation_checks.py`** — pure diagnostics returning DataFrames: `implied_correlation`
  (theoretical latent correlation), `loading_summary`, `compare_equity_correlations` (model vs.
  pairwise-complete weekly equity correlations), `stress_2020_loadings` (re-fit a/b on calendar
  2020 with peer-median fallback).
- **`validate_gaussian.py`** — numerical verification of the *simulation*, not of the economics:
  marginal PD z-scores, latent correlation vs. theory, Vasicek asymptotic + finite-granularity
  comparison, and a 10-name end-to-end run. Writes `validation_checks.csv`, `validation_pd.csv`,
  `validation_latent_correlation.csv`.
- **`Gaussian_Copula_Exploration.ipynb`** — 17-section Chinese-language walkthrough that
  **re-implements the core computations inline and imports none of the `.py` files**. It is a
  parallel copy, so any change to model logic in `copula.py` must be mirrored there or the two
  diverge. Its outputs go to `results/notebook/`.
- **`tests/test_copula.py`** — unit tests pin the exact numerical conventions below (hand-computed
  loss values, discrete ES boundary arithmetic, batch-size invariance, the reserved T interface).
  Treat them as the specification.

## Model conventions that must not be broken

These are deliberate decisions documented in `README.md` and locked by tests; changing one changes
published results.

- **Sign convention.** `direction` is default-risk direction, not buy/sell: `LONG` loses on
  default (own a bond, sold protection), `SHORT` gains (bought protection). `notional_usd` is
  always positive; `notional_signed_usd` carries the sign. Per-position loss is
  `(1 - recovery) * notional_signed_usd + pnl_usd` — the drop from today's value to default
  settlement. No accrued interest, coupons, or CDS premium carry.
- **Issuer netting before the default event.** All positions of an issuer are summed, then one
  default indicator is applied. Net losses may be **negative** (hedges) and must not be floored.
- **The full 225-issuer universe is always kept, sorted by `issuer_id`, with sectors sorted**, so
  that scenarios with different recoveries/loadings/positions share common random numbers. Never
  drop issuers that currently have no position.
- **`batch_size` must not alter the random stream.** `draw_latent_variables` draws one row per
  scenario (`(size, 1 + n_sectors + n_issuers)`); batching only bounds temporary array size.
  Normal and T-scale streams come from `SeedSequence(seed).spawn(2)`.
- **VaR/ES definition.** `capital_usd` *is* the 99.9% VaR with no expected-loss subtraction. VaR
  is the empirical inverse CDF; ES averages exactly the worst `(1-confidence)*N` observations with
  a fractional boundary observation, and `tail_weights()` splits weight evenly across tied
  boundary scenarios — this is what makes issuer and block `contribution_usd` sum exactly to ES.
  `incremental_var_usd` is leave-one-issuer-out VaR on the same scenarios and is **not** additive.
- **Bootstrap** resamples the simulated loss distribution via multinomial counts on compressed
  unique values (equivalent to the ordinary nonparametric bootstrap); the intervals capture Monte
  Carlo error only, not PD/loading/recovery estimation error.

## Data discipline

`data_v1/` is a **published, read-only snapshot** (valuation date 2026-10-14). Never edit its CSVs
or regenerate them to "fix" a problem — report it so the data owner reruns
`data_v1/scripts/` (`build_universe.py` → `estimate_nu.py` → `select_book.py` →
`build_portfolio.py`, which expect `inputs/` copied to a sibling `data/` folder) and publishes v2.

- `universe.csv` — 225 issuers: `pd_1y`, loadings `a`/`b`, `sector`, `loading_source`, SA risk
  weights. `portfolio.csv` is the position file (the plan's `positions.csv` does not exist).
- Known quirk: `portfolio.csv`'s `isin` column contains a stringified method object from a source
  script bug. pandas still parses the file and the model ignores the column — leave it.
- Some v1 loadings are sector-peer medians rather than own-name regressions (`loading_source`);
  Communications (XLC) regressions start 2018-06-29, so "all loadings use ten years" is false.
- `nu_estimate.csv` is key/value, not a one-row table:
  `pd.read_csv(..., index_col=0).iloc[:, 0].loc["nu_hat"]` ≈ 9.552.
- `data_v1` contains licensed data — never commit, redistribute, or upload it (including
  `2026creditrisk_team9-main.zip`). Share code, requirements, and cleared results only.

## Student-t is a reserved stub

`model="T"` raises `NotImplementedError` by design (Pair C's work), and a test asserts this.
Implementing it means exactly two functions:

1. `default_thresholds()` — `scipy.stats.t.ppf(pd_1y, df=nu)`, keeping target PDs unchanged.
2. `draw_latent_variables()` — build the same correlated Gaussian latents, then divide **the whole
   scenario row** by `sqrt(scale_rng.chisquare(nu) / nu)`; one shared scale per row, never per
   issuer.

Everything downstream (losses, VaR/ES, bootstrap, attribution, output) is reused as-is.

## Reference baseline (seed 772, 1M sims, 200 bootstrap, USD millions)

| scenario | 99.9% VaR | 99.9% ES |
| --- | ---: | ---: |
| base | 71.368 | 94.830 |
| lgd75 | 90.868 | 120.843 |
| load_up25 | 114.977 | 159.237 |
| load_down25 | 43.972 | 54.653 |
| load_2020 | 146.460 | 205.584 |

Base VaR bootstrap 95% CI [70.132, 72.448]; ES CI [92.868, 96.630]. If a refactor moves these
numbers, the refactor changed the model.
