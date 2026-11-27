# MF772 Team 9 — Default Risk Capital

Three models share this repository: Part A standardised approach (SA), Part B Gaussian copula,
Part C Student-t copula. This file covers the layout first, then Part B. Parts A and C are implemented
too and are documented in `part_a_sa/README.md` and `part_c_t/README.md`.

## Repository layout

```
core/              shared interface; A, B and C all import from here
  __init__.py        the single public API surface
  copula.py          the engine: input checks -> issuer losses -> defaults -> risk measures
  correlation_checks.py  factor diagnostics: implied correlation, loading summary, 2020 re-fit
  sa.py              Part A engine: MAR22 JTD, netting, HBR, risk weights, CDX look-through
part_a_sa/         Part A: run_sa.py, sa_hand_example.xlsx (see that directory's README)
part_b_gauss/      Part B: run_gauss.py, validate_gauss.py, exploration notebook
part_c_t/          Part C: run_t.py, validate_t.py, run_experiments.py, paired_intervals.py,
                     compare_models.py, random_books.py, build_rating_neutral_books.py, notebook
data_v1/           published read-only data package, valuation date 2026-10-14
results/           shared by all three models; files named results_<model>_<scenario>.csv
tests/             unittest; one command runs the whole repository
docs/              proposal, data spec, project plan, implementation write-up
```

Import from `core`, not from `core.copula`, so that the internals of `core/` can be reorganised
without touching any caller:

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core import load_inputs, run_model, save_results
```

**Part C's Student-t engine does not belong in `part_c_t/`.** `core/copula.py` is already the
shared engine for both Gaussian and Student-t; the Student-t model is two branches, in
`default_thresholds()` and `draw_latent_variables()`. See `part_c_t/README.md`.

## Part B: Gaussian copula

Implements the Pair B scope from the project plan: one-year default simulation, 99.9% VaR and ES,
bootstrap intervals, issuer contributions, correlation checks and a recovery-rate sensitivity.

The code is plain functions over pandas frames and NumPy arrays, laid out in the order
read inputs -> issuer losses -> simulate defaults -> risk measures -> save results.

## Start from the Jupyter notebook

`part_b_gauss/Gaussian_Copula_Exploration.ipynb` walks through the model in the order it was
explored: look at the real data, compute one bond and its CDS by hand, watch the factors and
default flags, understand VaR and ES on ten numbers, and only then run a million scenarios, the
bootstrap, the sensitivities and the validation. Each section has commentary in Chinese and keeps
the intermediate results and the stored output of a real run.

Sections 1-10 derive everything by hand — that is the point of the notebook — and a gate cell at
the end of section 10 asserts value by value that those hand-written functions agree with `core`.
**From section 11 on the notebook does `from core import ...`** rather than maintaining a second
copy of the model. It used to carry its own full implementation, and the two had already started
to disagree: the validation tables differed in both column names and values.

Install and open:

```powershell
python -m pip install -r requirements-notebook.txt
jupyter notebook part_b_gauss/Gaussian_Copula_Exploration.ipynb
```

Pick a Python kernel and run top to bottom, or use Restart Kernel and Run All. The production
parameters are in section 1: 1,000,000 simulations and 200 bootstrap replications. Notebook output
goes to `results/notebook/`, which is gitignored; the authoritative results are in `results/`
itself. That includes the Gaussian stress-book and hedge runs (`results_GAUSS_<label>.csv`, from
`part_c_t/run_experiments.py --models GAUSS`) and their paired VaR and ES intervals in
`paired_intervals.csv`.

## Data and files

The code reads the published `data_v1` and never rewrites it. The project plan mentioned
`positions.csv`; the file in the data package is `portfolio.csv`. The base book has 115 positions
across 105 issuers: 60 IG bonds, 40 HY bonds, 10 sold CDS protections and 5 bought protections.
The implementation uses this book rather than re-selecting the 50/35 bond names from the earlier
draft of the plan.

| File | Role |
| --- | --- |
| `core/__init__.py` | The single public API surface; A, B and C import from here |
| `core/copula.py` | Simulation engine, risk statistics, issuer losses, CSV output |
| `core/correlation_checks.py` | Implied correlation, equity-correlation comparison, 2020 re-fit |
| `core/sa.py` | MAR22 standardised default risk charge and the CDX look-through split |
| `part_a_sa/run_sa.py` | Entry point for the standardised charge on the base book and scenario books |
| `tests/test_sa.py` | Pins SA to the hand-worked example, the MAR22 rules and the base number |
| `tests/test_experiments.py` | Checks the three-engine experiment runner |
| `part_b_gauss/run_gauss.py` | Entry point for the baseline, the sensitivities and ad-hoc stress runs |
| `part_b_gauss/validate_gauss.py` | PD, latent correlation, Vasicek and small-book validation |
| `part_b_gauss/Gaussian_Copula_Exploration.ipynb` | The step-by-step notebook, with stored output |
| `part_c_t/run_t.py` | Entry point for the Student-t scenarios and the ν sweep |
| `part_c_t/validate_t.py` | PD, Gaussian-limit, tail-dependence and t-Vasicek validation |
| `part_c_t/run_experiments.py` | Sends each stress book and hedge through all three engines |
| `part_c_t/compare_models.py` | Comparison tables and figures across SA, Gaussian and Student-t |
| `part_c_t/Student_t_Copula_Exploration.ipynb` | The Student-t notebook, with derivations and stored output |
| `tests/test_copula.py` | Unit tests: loss direction, discrete ES, Student-t rules, interface and input checks |
| `tests/test_regression.py` | Pins the published Gaussian and Student-t VaR/ES and invariants on the real book |
| `data_v1/universe.csv` | PD, loadings, sector and more for all 225 issuers |
| `data_v1/portfolio.csv` | Every position in the base book with its current valuation |
| `results/` | Tables and plots from a run; `results/notebook/` is the notebook's, and gitignored |

## Running it

Open a terminal in the repository root, install the dependencies and run:

```powershell
python -m pip install -r requirements.txt
python part_b_gauss/run_gauss.py
```

The defaults are 1,000,000 simulations, seed 772, 99.9% confidence, 200 bootstrap replications and
a 40% baseline recovery. To check that the code runs at all, lower the simulation count:

```powershell
python part_b_gauss/run_gauss.py --n-sims 20000 --n-bootstrap 30 --output-dir results/smoke
```

A small run only exercises the code path. Reportable 99.9% tail numbers use the 1,000,000
simulations the plan asks for.

```powershell
python part_b_gauss/run_gauss.py --scenario all
python part_b_gauss/validate_gauss.py
python -m unittest discover -s tests -v
```

The regression tests run their fast part by default, a few seconds. To reproduce the published
1,000,000-simulation numbers of both copulas, about 90 seconds:

```powershell
MF772_SLOW=1 python -m unittest tests.test_regression -v
```

**Ad-hoc stress runs need no code change.** The model parameters are command line flags, and the
run prints the capital:

```powershell
python part_b_gauss/run_gauss.py --recovery 0.30 --loading-mult 1.5 --n-sims 200000
```

A run that passes `--recovery` or `--loading-mult` tags the scenario label automatically
(`base_rec30_mult150`), so it cannot overwrite the published files in `results/`. The named
scenarios live in the `SCENARIOS` table at the top of `run_gauss.py`; adding one is adding a table
entry.

`--scenario all` runs the scenarios below in order; `--scenario` also takes a single one.

| Scenario | Change relative to the baseline |
| --- | --- |
| `base` | 40% recovery, v1 loadings |
| `lgd75` | Recovery 25%, that is 75% LGD |
| `load_up25` | a and b both multiplied by 1.25, systematic variance capped at 0.95 |
| `load_down25` | a and b both multiplied by 0.75 |
| `load_2020` | Loadings re-estimated on 2020 weekly returns |

`load_2020` needs `data_v1/inputs/equity_weekly.csv`. `--data-dir`, `--output-dir`, `--seed`,
`--batch-size` and `--confidence` set the input directory, output directory, seed, batch size and
confidence level. Re-running overwrites result files of the same name.

## How losses are computed

`direction` is the default-risk direction: LONG loses on default, which covers holding a bond and
selling protection; SHORT gains on default, which covers buying protection. `notional_usd` is
always positive, and `notional_signed_usd` is positive for LONG and negative for SHORT.

Each position's loss on default is:

```text
loss_if_default = (1 - recovery) * notional_signed_usd + pnl_usd
```

This is the drop from today's value to the default settlement value. For bonds `pnl_usd` is clean
market value minus par; for CDS it is the current mark to market to the holder. The model excludes
accrued interest, future coupons and CDS premium carry, and it does not simulate market value
changes in the absence of default.

All positions of one issuer are summed before a single default event is applied. A bond and a
bought protection of equal notional, for instance, cancel the LGD on that notional but keep the net
P&L of the two current valuations. A net loss may be negative; hedging gains are not floored at
zero.

## Steps in the Gaussian simulation

Each scenario draws one standard normal market factor, one independent standard normal factor per
sector, and one independent standard normal residual per issuer. The latent variable of issuer i
is:

```text
X_i = a_i * market + b_i * sector_i + sqrt(1 - a_i^2 - b_i^2) * residual_i
```

Issuer i defaults within the year when `X_i < norm.ppf(pd_1y_i)`. Summing the default losses of
all issuers gives the portfolio loss for that scenario. The implied latent correlation is
`a_i*a_j + b_i*b_j` for two names in the same sector and `a_i*a_j` across sectors. That is a latent
correlation, not the correlation of the binary default indicators.

Every scenario keeps the full set of 225 issuers, sorted by `issuer_id`, with sectors in a fixed
order too. Reusing the seed therefore lets runs with different recoveries, loadings or positions
share the same underlying normal draws. Batching bounds the size of the temporary arrays and does
not change the sequence of Gaussian draws. Do not drop issuers that happen to have no position when
comparing scenarios.

## What VaR and ES mean here

`capital_usd` is the 99.9% VaR, with no expected loss subtracted. VaR is the inverse of the
empirical distribution, that is the smallest loss reaching the stated cumulative probability.

ES averages the worst 0.1% of scenarios, using a fractional weight when the boundary does not fall
on a whole scenario. When losses tie at the boundary, the contribution calculation splits the
weight evenly across those scenarios. This avoids taking `loss >= VaR`, which pulls too many
scenarios into the tail of a discrete loss distribution.

`contribution_usd` is an issuer's average loss contribution within the portfolio ES tail, and the
contributions sum to ES. The block table uses the same portfolio tail, so the blocks also sum to
ES. `incremental_var_usd` is the full-portfolio VaR minus the VaR with all of that issuer's
positions removed, over the same simulated scenarios; these increments generally do not add up to
the portfolio VaR.

The bootstrap resamples the simulated portfolio loss distribution and reports percentile 95%
intervals. The code compresses repeated loss values first and then draws multinomial counts, which
is equivalent to the ordinary nonparametric bootstrap. The intervals reflect Monte Carlo sampling
error at fixed inputs only; they carry no uncertainty from the PD, loading or recovery estimates.

## Output files

The data spec proposed a single CSV holding both the summary and the issuer table. To keep them
easy to read with pandas and from the team's runners, they are separate rectangular CSVs with
consistent structure:

| Example file | Contents |
| --- | --- |
| `results_GAUSS_base.csv` | One-row scenario summary |
| `results_GAUSS_base_issuers.csv` | Per-issuer ES contribution, incremental VaR, simulated PD |
| `results_GAUSS_base_blocks.csv` | ES contribution per book block |
| `gaussian_summary.csv` | Every scenario of this run, in one table |
| `convergence_GAUSS_base.csv` and `.png` | VaR and ES over prefixes of the same simulation |
| `top_issuers_GAUSS_base.png` | The ten largest ES contributors |
| `loading_summary.csv` | Loadings and systematic variance by sector |
| `equity_correlation_pairs.csv` | Implied versus sample equity correlation, pair by pair |
| `loadings_2020.csv` | The loadings used by the 2020 scenario, and where each came from |
| `run_environment.json` | Interpreter and library versions, seed, counts, input SHA-256 |

In the summary, `ci_lo_usd` and `ci_hi_usd` are the VaR interval and `es_ci_lo_usd` and
`es_ci_hi_usd` the ES interval. `n_sims`, `seed`, `n_bootstrap`, `recovery` and the run timestamp
are there for reproduction.

## Validation checks and data limitations

The production run used Python 3.13.9, NumPy 2.4.1, pandas 3.0.0 and SciPy 1.17.0, with seed 772,
1,000,000 simulations per scenario and 200 bootstrap replications. Results in USD millions:

| Scenario | 99.9% VaR | 99.9% ES |
| --- | ---: | ---: |
| base | 71.368 | 94.830 |
| lgd75 | 90.868 | 120.843 |
| load_up25 | 114.977 | 159.237 |
| load_down25 | 43.972 | 54.653 |
| load_2020 | 146.460 | 205.584 |

The baseline bootstrap 95% intervals are [70.132, 72.448] for VaR and [92.868, 96.630] for ES, in
USD millions. All unit tests, including the regression tests (86 as of 27 Nov 2026, after the Student-t, SA,
runner and Pair C extra-check tests were added), and all 5 numerical validation checks pass. The full write-up, in Chinese, is `docs/Gaussian_Copula_Implementation_CN.pdf`.

### Cross-platform reproducibility

**VaR and ES reproduce across platforms; the bootstrap intervals do not.** Re-running the same code
and seed 772 on macOS on 2026-11-08, under Python 3.11.13 with numpy 2.4.4 / pandas 3.0.2 /
scipy 1.17.1, reproduced the 99.9% VaR and ES of all five scenarios in the table above to the third
decimal. The baseline bootstrap intervals, however, came out as VaR [70.132, 72.428] and
ES [92.634, 96.892] USD millions, 0.02 to 0.26 USD millions away from the Windows values.

Repeated runs on one machine are identical, so this is not randomness. VaR and ES only compare and
partition losses, while the bootstrap goes through `rng.multinomial`, which uses transcendental
functions internally; once one draw diverges the rest of the stream shifts with it. The issuer and
block attribution tables also differ at the 1e-10 to 1e-8 USD level, from the summation order of
the matrix multiplication under different BLAS builds.

**Quote the intervals together with the environment that produced them**, recorded in
`results/run_environment.json`. For the same reason `tests/test_regression.py` pins VaR and ES but
not the intervals: pinning them would fail on one platform or the other.

`part_b_gauss/validate_gauss.py` writes `validation_checks.csv`, `validation_pd.csv` and
`validation_latent_correlation.csv`. It checks simulated PD against target PD, sample latent
correlation against the implied correlation, a uniform portfolio against the Vasicek formula, and a
full run on a ten-issuer book. The unit tests cover the deterministic details separately. Sample
equity correlations not matching the model is a question of model fit, and should not be conflated
with whether the random number engine is correct.

Some v1 loadings come from peer medians rather than the issuer's own regression; the source of each
is in `loading_source`. Communications uses XLC and its direct regressions start on 2018-06-29,
433 weeks, so it is not accurate to say every loading uses a ten-year regression. The equity
correlation comparison records the actual number of weeks and the proxy ticker for each pair.

The 2020 loadings keep v1's eligibility for direct estimation and re-run the regression where 2020
has at least 26 complete weekly returns; other names take the peer median from the stress window.
Negative loadings are set to zero and systematic variance is capped at 0.95. The result is a
sensitivity test on a shorter sample.

The `isin` column of `portfolio.csv` contains a string formed by a source script writing out a
method object by mistake. pandas reads the CSV fine and the model does not use that column, so the
published data needs no change. If ISINs are ever used for bond matching, the data owner should fix
it and publish a new version.

## Interface for Student-t and for experiment runners

The public call looks like this and returns a plain dictionary, so downstream code can use it
directly:

```python
from core import load_inputs, run_model, save_results

universe, positions = load_inputs("data_v1")
result = run_model(universe, positions, model="GAUSS", scenario="base",
                   n_sims=1_000_000, seed=772, recovery=0.40)
save_results(result, "results")
# result["summary"]: summary dictionary
# result["issuers"], result["blocks"]: DataFrames
# result["losses"]: portfolio loss for every simulated scenario
```

`model="T"` with `nu` runs the Student-t copula through the same call:

```python
result = run_model(universe, positions, model="T", nu=nu, scenario="base",
                   n_sims=1_000_000, seed=772, recovery=0.40)
```

The Student-t model is the T branches of `default_thresholds()` and `draw_latent_variables()`
**in `core/copula.py`**:

1. Thresholds come from `scipy.stats.t.ppf(pd_1y, df=nu)`, leaving the target PDs unchanged.
2. The same correlated Gaussian latents are built first. One independent value per scenario is
   drawn with `scale_rng.chisquare(nu, size=(size, 1))` and that whole row of latents is divided by
   `sqrt(chi2_draw / nu)`. Every issuer in a row shares that scale; it must not be drawn per issuer.
3. The loss, VaR, ES, bootstrap and output code is reused unchanged.

On the base book the Student-t 99.9% VaR is 115.776 and the ES 163.310 USD millions at the
estimated ν, against 71.368 and 94.830 under Gaussian. The scenarios, the ν sweep, the validation
and the comparison tables are in `part_c_t/README.md`. The standardised charge on the same book is
76.540 USD millions (`part_a_sa/README.md`).

`nu_estimate.csv` is in key-value form, not a one-row parameter table. Read the current estimate
like this:

```python
import pandas as pd
nu_values = pd.read_csv("data_v1/nu_estimate.csv", index_col=0).iloc[:, 0]
nu = float(nu_values.loc["nu_hat"])  # about 9.552036
```

Concentration or CDS hedge positions from Pair A can go straight into `run_model()` as a new
`positions` frame, or be read with `--positions`; PDs after a downgrade belong in `pd_1y` on a copy
of `universe`. To turn such an experiment into a named scenario, add one entry to the `SCENARIOS`
table at the top of `part_b_gauss/run_gauss.py` — no change to the control flow. Split index hedges
into issuer CDS positions first, and keep using the same full issuer set in every scenario. Choosing
the names and building the positions for these experiments is still the owner's job.

## Submitting the code

The data package contains licensed data. `data_v1/` is version controlled inside this private team
repository, which is how the data owner published it. When submitting or sharing **externally**
under the project plan, include only the code, the dependency list and results cleared for sharing;
do not redistribute `data_v1` or any ZIP containing the raw data.
