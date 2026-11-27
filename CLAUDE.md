# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

MF772 (BU credit-risk course) group project, Team 9. Three models share this repository:
Part A standardised approach (SA), Part B Gaussian copula, Part C Student-t copula. The book is
115 positions / 105 issuers drawn from a 225-name CDX.NA.IG/HY series 47 universe, valuation date
2026-10-14.

**All three parts are implemented.** Part A's engine is `core/sa.py`, its runner `part_a_sa/run_sa.py`. `part_a_sa/README.md` and
`part_c_t/README.md` say what goes where — read them before adding anything to either part.

Group remote: `https://github.com/ywang227/2026creditrisk_team9` (private).

Language: `README.md`, `part_a_sa/README.md`, `part_c_t/README.md`, code and docstrings are in
English. `data_v1/README.md` belongs to the data owner and stays in Chinese — do not translate it.
Part B's notebook commentary is Chinese, since it is a teaching document; keep it that way unless
asked. Part C's notebook is in English.

No build system, packaging, or linter — plain modules run as scripts, with `sys.path` set from the
repository root.

## Layout and the import rule

```
core/          shared interface: __init__.py (public API), copula.py, sa.py, correlation_checks.py
part_a_sa/     run_sa.py, sa_hand_example.xlsx
part_b_gauss/  run_gauss.py, validate_gauss.py, exploration notebook
part_c_t/      run_t.py, validate_t.py, run_experiments.py, paired_intervals.py,
               compare_models.py, random_books.py, build_rating_neutral_books.py
               (+ extra_books/), notebook
data_v1/       published read-only data package
books/         Pair A's stress and hedge books (build_books.py rebuilds them from data_v1)
results/       all three models' outputs: results_<model>_<scenario>.csv, in this folder
               itself — never a subfolder, which compare_models.py would not read
tests/         test_copula.py (engine rules), test_regression.py (published numbers), test_sa.py,
               test_experiments.py (the three-engine runner, the noise rule end to end, the hedge
               ranks), test_paired_intervals.py (the noise rule's interval),
               test_books.py, test_hedges.py (Pair A's stress and hedge books),
               test_extra_checks.py (rating-neutral books, random books, LGD-75 blocks, ES tornado)
```

**Always import from `core`, never from `core.copula` or `core.correlation_checks`.**
`core/__init__.py` is the single public surface, so the package internals can be reorganised
without touching the parts. Runners and tests do:

```python
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core import load_inputs, run_model, save_results
```

**Part C's Student-t engine does not go in `part_c_t/`.** `core/copula.py` is the shared engine;
the Student-t model is two branches inside `default_thresholds()` and `draw_latent_variables()`.
`part_c_t/README.md` spells out both, and `tests/test_copula.py::StudentTTests` pins the one thing
that is easy to get wrong: the chi-square scale is shared across every issuer in a scenario row,
never drawn per issuer. `part_c_t/run_t.py` takes its named scenarios from the `SCENARIOS` table in
`part_b_gauss/run_gauss.py`, so that table is the single place to add a scenario for both copulas.

## Environment

Run everything with the `llm311` conda env — it matches the published library versions and needs
no installs:

```bash
PY=~/anaconda3/envs/llm311/bin/python     # numpy 2.4.4, pandas 3.0.2, scipy 1.17.1, nbconvert
```

The system Python 3.9 has none of the dependencies. The published results came from Windows with
Python 3.13.9 / numpy 2.4.1 / pandas 3.0.0 / scipy 1.17.0. Other conda envs (`dl`, `6.86x`,
`pyfinance`) are pandas 2.x — fine for browsing the notebook interactively, not for producing
numbers.

## Commands

```bash
$PY part_b_gauss/run_gauss.py                       # base scenario, 1,000,000 sims, seed 772
$PY part_b_gauss/run_gauss.py --scenario all        # base, lgd75, load_up25, load_down25, load_2020
$PY part_b_gauss/run_gauss.py --n-sims 20000 --n-bootstrap 30 --output-dir results/smoke
$PY part_b_gauss/validate_gauss.py                  # 5 numerical checks; exits 1 if any fail

$PY part_c_t/run_t.py --scenario all                # 5 shared scenarios at nu_hat + nu_4/8/15/30
$PY part_c_t/run_t.py --n-sims 20000 --n-bootstrap 30 --output-dir results/smoke
$PY part_c_t/validate_t.py                          # Student-t checks; exits 1 if any fail
$PY part_c_t/compare_models.py                      # comparison tables + figures; simulates nothing

$PY part_a_sa/run_sa.py --scenario all              # SA: base + 4 assumption-only rows (unchanged)
$PY part_c_t/run_experiments.py --manifest part_c_t/experiments_manifest.csv --models T  # Pair C's book runs
$PY part_c_t/run_experiments.py --manifest part_c_t/experiments_manifest.csv --models GAUSS  # Pair B's
$PY part_c_t/paired_intervals.py                    # noise rule, every Student-t change, ~5 min
$PY part_c_t/paired_intervals.py --models GAUSS     # the same for every Gaussian change
$PY part_c_t/random_books.py                        # selection-bias check, T (--models GAUSS / SA)
$PY part_c_t/build_rating_neutral_books.py          # rebuild part_c_t/extra_books/
$PY books/build_books.py                            # rebuild Pair A's week-3 stress books
$PY books/build_hedges.py                           # rebuild Pair A's week-4 hedge books
$PY -m unittest discover -s tests                   # 86 tests, ~15s
MF772_SLOW=1 $PY -m unittest tests.test_regression  # reproduce the 1M numbers, GAUSS and T, ~90s
$PY -m unittest tests.test_copula.TailTests.test_discrete_var_and_fractional_tail_mass  # one test
```

Ad-hoc stress runs need no code change — the model parameters are flags, and the run prints a
capital block:

```bash
$PY part_b_gauss/run_gauss.py --recovery 0.30 --loading-mult 1.5 --n-sims 200000
```

An override tags the scenario label (`base_rec30_mult150`), so such a run cannot overwrite a
published file even without `--output-dir`. Named scenarios live in the `SCENARIOS` table at the
top of `run_gauss.py`; a new scenario is one table entry, not a new branch.

A full 5-scenario 1M run is ~70s plus bootstrap; use the smoke flags while iterating.

`run_t.py` has the same flags plus `--nu`, and `--positions`/`--universe` for a scenario book.
Those two require `--label`, which names the scenario, so a custom book cannot overwrite
`results_T_base.csv`. `run_gauss.py --positions`/`--universe` also require `--label` and default
to the gitignored `results/check/`; published book runs come from `run_experiments.py`.

## Model conventions that must not be broken

Deliberate decisions documented in `README.md` and locked by tests; changing one changes published
results.

- **Sign convention.** `direction` is default-risk direction, not buy/sell: `LONG` loses on
  default (own a bond, sold protection), `SHORT` gains (bought protection). `notional_usd` is
  always positive; `notional_signed_usd` carries the sign. Per-position loss is
  `(1 - recovery) * notional_signed_usd + pnl_usd` — the drop from today's value to default
  settlement. No accrued interest, coupons, or CDS premium carry.
- **Issuer netting before the default event.** All positions of an issuer are summed, then one
  default indicator is applied. Net losses may be **negative** (hedges) and must not be floored.
- **The full 225-issuer universe is always kept, sorted by `issuer_id`, with sectors sorted**, so
  scenarios with different recoveries/loadings/positions share common random numbers. Never drop
  issuers that currently have no position.
- **`batch_size` must not alter the random stream.** `draw_latent_variables` draws one row per
  scenario; batching only bounds temporary array size. Normal and T-scale streams come from
  `SeedSequence(seed).spawn(2)`.
- **Student-t reuses the Gaussian draws.** `model="T"` consumes the normal stream exactly as
  `GAUSS` does, then divides each scenario row by
  `sqrt(scale_rng.chisquare(nu, size=(size, 1)) / nu)`. Thresholds are `t.ppf(pd_1y, df=nu)`, so
  target PDs are unchanged. `nu` must be given for `T` and must be `None` for `GAUSS`.
- **VaR/ES definition.** `capital_usd` *is* the 99.9% VaR with no expected-loss subtraction. VaR
  is the empirical inverse CDF; ES averages exactly the worst `(1-confidence)*N` observations with
  a fractional boundary observation, and `tail_weights()` splits weight evenly across tied
  boundary scenarios — this is what makes issuer and block `contribution_usd` sum exactly to ES.
  `incremental_var_usd` is leave-one-issuer-out VaR on the same scenarios and is **not** additive.
- **Bootstrap** resamples the simulated loss distribution via multinomial counts on compressed
  unique values; the intervals capture Monte Carlo error only, not PD/loading/recovery estimation
  error.

- **Stress books and hedges go through `part_c_t/run_experiments.py`**, never one runner at a
  time: it runs all three engines with the base run's seed and scenario count and refuses a base
  made with other settings. Hedges are rows added to the base book (`add_positions`); a changed
  universe must update `rw_sa` and `pd_1y` with `rating_final`. Labels of the assumption
  scenarios are reserved. Order: `run_experiments.py` → `paired_intervals.py` →
  `compare_models.py`, all on the same results folder.
- **Each pair runs its own engine.** Pair C runs books with `--models T`, Pair B with
  `--models GAUSS`; SA book runs are Pair A's. Do not write `results_GAUSS_*` or edit `core/` (Pair B's) or
  `part_b_gauss/` from Part C work; `part_c_t/run_log.md` is where numbers for another pair go.
- **Noise rule.** A copula change is real only if its paired 95% interval excludes zero
  (`part_c_t/paired_intervals.py`: 200 samples of scenario indices at seed 773, the same indices
  for the run and its base). It re-simulates every Student-t run and checks its VaR/ES against
  the results file; `compare_models.py` ignores an interval whose run has changed since.
- **Hedge ranks** live only in `hedge_comparison.csv` (`compare_models.HEDGE_VIEWS`): (a), (b), (c)
  at equal notional; (a) and the `_eqcost` books at equal cost; (a-SA) unranked.
- **Book comparison methods:** `compare_models.BOOK_MODELS` is `["SA", "GAUSS", "T"]`: all 16
  books (the 14 of standard v2.0 plus the 2 rating-neutral `*_bbbfund` books added on 27 Nov) have
  results from all three methods in `results/`, as does the random-book check.
- **Copula-to-SA comparisons are on the capital scale.** Copula issuer and block contributions add
  up to ES; `compare_models.py` multiplies them by that model's VaR / ES (`*_capital_usd`) before
  dividing by SA. Never divide a raw ES contribution by an SA contribution.
- **SA uses the signed notional.** `JTD = max/min(lgd_sa * notional_signed_usd + pnl_usd, 0)`;
  the unsigned notional zeroes every hedge. Issuer/block contributions sum to the charge before
  its floor. Base K_SA = 76.540 USD mm, HBR 0.992, pinned in `tests/test_sa.py`.

## Cross-platform reproducibility

**VaR and ES reproduce across platforms; bootstrap intervals do not.** Measured 2026-11-08 under
`llm311` on macOS, same code and seed: all five scenarios' VaR/ES match the published numbers to
the reported three decimals, but base bootstrap CIs come out VaR [70.132, 72.428] /
ES [92.634, 96.892] against the published Windows [70.132, 72.448] / [92.868, 96.630]. Issuer and
block attribution differ at 1e-10..1e-8 USD (BLAS summation order in the matmul).

The Student-t numbers were produced on Linux (Python 3.13.18, numpy 2.5.3) and reproduce exactly on
macOS (Anaconda Python 3.13, 2026-11-11). They depend on one more stream, `Generator.chisquare`; if
`MF772_SLOW=1 ... tests.test_regression` fails for T where it passes for GAUSS on some other
machine, that stream differs there: rerun `part_c_t/run_t.py --scenario all` and re-pin.

So: pin VaR/ES in tests, never the intervals — `tests/test_regression.py` says this in its
docstring, do not tighten it. Quote intervals only alongside the environment that produced them
(`results/run_environment.json`, now written by the runner).

## Notebook

`part_b_gauss/Gaussian_Copula_Exploration.ipynb` is a 17-section Chinese walkthrough.
**Sections 1–10 hand-write the engine on purpose** (one bond, then ten numbers) and a gate cell at
the end of section 10 asserts those hand-written functions agree value-for-value with `core`.
**Section 11 onward imports from `core` and `validate_gauss`.** If you change engine logic, the
gate cell is what catches drift — do not delete it, and do not "simplify" sections 1–10 into
imports.

`part_c_t/Student_t_Copula_Exploration.ipynb` is the English Part C walkthrough. It hand-writes
only the two Student-t steps, gates them against `core` in section 4, and imports `core` and
`validate_t` for everything else; it re-executes in about two minutes.

Both notebooks write to `results/notebook/`, which is gitignored; the authoritative results are in
`results/` itself. Re-executing it takes several minutes at `N_SIMS = 1_000_000`:

```bash
$PY -m nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=1800 part_b_gauss/Gaussian_Copula_Exploration.ipynb
```

## Data discipline

`data_v1/` is a **published, read-only snapshot** and **is tracked in git** — the data owner
committed it that way, so do not gitignore it. Never edit its CSVs or regenerate them to "fix" a
problem; report it so the owner reruns `data_v1/scripts/` (`build_universe.py` → `estimate_nu.py`
→ `select_book.py` → `build_portfolio.py`, which expect `inputs/` copied to a sibling `data/`
folder) and publishes v2. The "don't redistribute" rule in the README is about external
submission, not this private group repo.

- `universe.csv` — 225 issuers: `pd_1y`, loadings `a`/`b`, `sector`, `loading_source`, SA risk
  weights. `portfolio.csv` is the position file (the plan's `positions.csv` does not exist).
- Known quirk: `portfolio.csv`'s `isin` column contains a stringified method object from a source
  script bug, spanning several quoted lines. pandas parses it and the model ignores the column —
  leave it.
- Some v1 loadings are sector-peer medians rather than own-name regressions (`loading_source`);
  Communications (XLC) regressions start 2018-06-29, so "all loadings use ten years" is false.
- `nu_estimate.csv` is key/value, not a one-row table:
  `pd.read_csv(..., index_col=0).iloc[:, 0].loc["nu_hat"]` ≈ 9.552.

## Reference baseline (seed 772, 1M sims, 200 bootstrap, USD millions)

| scenario | 99.9% VaR | 99.9% ES |
| --- | ---: | ---: |
| base | 71.368 | 94.830 |
| lgd75 | 90.868 | 120.843 |
| load_up25 | 114.977 | 159.237 |
| load_down25 | 43.972 | 54.653 |
| load_2020 | 146.460 | 205.584 |

Student-t, same seed and counts (`nu_hat` = 9.552 unless the name says otherwise):

| scenario | 99.9% VaR | 99.9% ES |
| --- | ---: | ---: |
| base | 115.776 | 163.310 |
| lgd75 | 147.719 | 208.536 |
| load_up25 | 153.406 | 222.376 |
| load_down25 | 88.483 | 119.357 |
| load_2020 | 185.457 | 267.221 |
| nu_4 | 165.093 | 234.631 |
| nu_8 | 126.269 | 175.660 |
| nu_15 | 100.890 | 139.144 |
| nu_30 | 86.399 | 118.914 |

If a refactor moves these, the refactor changed the model. `MF772_SLOW=1` runs the test that
checks them.
