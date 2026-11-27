# Part C — Student-t copula

Part C is implemented: the Student-t model runs through the shared engine, the base book and the
ν sweep have 1,000,000-scenario results in `results/`, and the validation checks pass. With Part A
in, the baseline compares all three methods. All 14 week 3–4 books (eight stress books, six hedge
packages) have Student-t results from `run_experiments.py --models T`, next to Pair A's SA runs;
every result, the noise rule's paired intervals and the hedge table sit in `results/` itself.
Pair B's Gaussian book runs (`--models GAUSS`) are in `results/` too, so the book comparison covers
all three methods; they reproduce the Gaussian numbers `run_log.md` recorded on 24 Nov.

## The one thing to read first: the engine is not in this directory

**There is no second t copula engine here, and there should not be one.** `core/copula.py` is the
shared engine for both Gaussian and Student-t. The Student-t model is **two branches inside two
functions** there:

```python
# default_thresholds(): the t quantile of the same PD, so the target PDs are unchanged
return student_t.ppf(pd_1y, df=nu)

# draw_latent_variables(): the same correlated normals as GAUSS, then one scale per scenario row
latent = market * a + sector * b + residual * residual_loading
scale = np.sqrt(scale_rng.chisquare(nu, size=(size, 1)) / nu)
latent = latent / scale
```

**Every issuer in a scenario (one row) shares that single scale** — note `size=(size, 1)`. Drawing
it per issuer still gives every name a t margin and still reproduces every PD, so a check of the
margins shows nothing wrong, but there is no shared shock left: tail dependence is gone and joint
defaults come out even rarer than under the Gaussian copula. `tests/test_copula.py::StudentTTests`
pins the shared scale. `scale_rng` is the second stream from `SeedSequence(seed).spawn(2)`; the
normal stream is consumed exactly as in the Gaussian model, so at one seed both models start from
the same normals.

Everything downstream — losses, VaR/ES, the bootstrap, issuer and block attribution, CSV output —
is reused unchanged.

## What is in this directory

| File | Role |
| --- | --- |
| `run_t.py` | Runs the Student-t scenarios and writes `results_T_<scenario>.csv` |
| `validate_t.py` | Numerical checks of the T branch; exits 1 if any fail |
| `run_experiments.py` | Sends each stress book and hedge through SA, Gaussian and Student-t; writes `experiments.csv` |
| `experiments_manifest.csv` | The 14 week 3–4 books plus the 2 rating-neutral books `run_experiments.py` runs, with each hedge's annual cost |
| `build_rating_neutral_books.py`, `extra_books/` | The professor's rating-neutral concentration test: LEN and BBY at 20%, funded only by bonds with the same SA risk weight |
| `random_books.py` | Selection-bias check: base capital of the 20 random control books in `data_v1/book_random.csv` against the published book |
| `paired_intervals.py` | The noise rule: paired-difference intervals for every copula change; writes `paired_intervals.csv` |
| `compare_models.py` | Merges every model's results into comparison tables, the hedge table and the shared figures |
| `Student_t_Copula_Exploration.ipynb` | Step-by-step notebook with derivations and stored output |

## Running it

From the repository root:

```powershell
python part_c_t/run_t.py                     # base book at the estimated nu
python part_c_t/run_t.py --scenario all      # Part B's five scenarios at nu_hat, then the nu sweep
python part_c_t/run_t.py --scenario sweep    # base, nu_4, nu_8, nu_15, nu_30
python part_c_t/validate_t.py                # the checks below, about 30 seconds
python part_c_t/run_experiments.py --manifest part_c_t/experiments_manifest.csv --models T
python part_c_t/paired_intervals.py          # noise rule for every Student-t change, ~5 minutes
python part_c_t/random_books.py              # selection-bias check, Student-t, ~15 seconds
python part_c_t/compare_models.py            # tables and figures from whatever is in results/
```

`python part_c_t/build_rating_neutral_books.py` rebuilds `extra_books/` (only needed if the data
change). `random_books.py --models SA GAUSS T` reruns the selection check for all three methods;
`run_experiments.py --manifest part_c_t/experiments_manifest.csv` runs every book through all
three.

**One results folder.** Every runner, `paired_intervals.py` and `compare_models.py` read and write
`results/` itself (or the same `--output-dir` / `--results-dir` throughout). Never park a run in a
subfolder: `compare_models.py` reads one folder only, so results kept elsewhere silently drop out of
every table and figure.

The defaults match Part B: 1,000,000 scenarios, seed 772, 99.9% confidence, 200 bootstrap
replications, 40% recovery. `--scenario all` takes about 75 seconds. To check that the code runs:

```powershell
python part_c_t/run_t.py --n-sims 20000 --n-bootstrap 30 --output-dir results/smoke
```

`--recovery`, `--loading-mult` and `--nu` override a scenario and tag its label
(`base_rec30_nu12`), so an ad-hoc run cannot overwrite a published file.

## Scenarios

The named scenarios are **not** redefined here. `run_t.py` imports the `SCENARIOS` table from
`part_b_gauss/run_gauss.py` and runs each entry at the estimated ν, so a scenario added to that
table runs under Student-t with no change in this directory.

| Scenario | ν | Change relative to the baseline |
| --- | ---: | --- |
| `base`, `lgd75`, `load_up25`, `load_down25`, `load_2020` | 9.552 | As in Part B |
| `nu_4`, `nu_8`, `nu_15`, `nu_30` | 4, 8, 15, 30 | Base book, only ν changes |

The Gaussian limit of the sweep is `results_GAUSS_base.csv`; `validate_t.py` checks that a very
large ν reproduces it.

### Stress books and hedges: `run_experiments.py`, then `paired_intervals.py`

The runner can send the week 3 stress books and the week 4 hedges through all three engines in one
command. **Pair C runs it with `--models T`:** the SA book runs are Pair A's and the Gaussian ones
Pair B's, and the runner keeps rows it was not asked to run. Each experiment is a row of
`experiments_manifest.csv`, for example:

```csv
label,kind,positions,universe,add_positions,hedge_cost_usd,description
fallen_angel,stress,,books/fallen_angel_universe.csv,,,The book's 10 BBB- issuers downgraded to BB+ (S1)
conc_len_20pct,stress,books/conc_len_20pct.csv,,,,Lennar (BBB) bond at 20% of bond notional (S2-S3)
hedge_a,hedge,,,books/hedge_a_rows.csv,806892.27,(a) matching protection on the Gaussian top five
```

| Column | Meaning |
| --- | --- |
| `kind` | `stress` replaces the base book; `hedge` adds rows to it |
| `positions` | Stress: the whole position file of the scenario book |
| `universe` | Stress: a changed universe, e.g. downgraded names. `rw_sa` and `pd_1y` must move with `rating_final`; the runner refuses a stale risk weight |
| `add_positions` | Hedge: only the hedge rows (`books/<ID>_rows.csv`). Index hedges already split by `core.decompose_index`; every row needs a `maturity` |
| `hedge_cost_usd` | Annual cost in USD at the 5Y mid, from `books/hedge_costs.csv` (optional) |

Paths are relative to the repository root; lines starting with `#` are ignored.

```bash
python part_c_t/run_experiments.py --manifest part_c_t/experiments_manifest.csv --models T   # ~3 min
python part_c_t/run_experiments.py --label hedge_a --kind hedge --models T \
    --add-positions books/hedge_a_rows.csv
python part_c_t/paired_intervals.py                      # or --labels hedge_a, merged into the table
python part_c_t/compare_models.py
```

Each experiment writes `results_<MODEL>_<label>*.csv` for SA, Gaussian and Student-t (at ν̂), with
the same seed and scenario count as the base runs, so a change in capital is the change in the book
and not simulation noise. The runner refuses to compare against a base run made with other
settings. `experiments.csv` holds one row per experiment and model:

| Column | Stress books and hedges | Hedges only |
| --- | --- | --- |
| `capital_usd`, `base_capital_usd`, `change_usd`, `change_pct` | Capital and its change against that model's base book | |
| `es_usd`, `base_es_usd` | Copula ES of the book and of the base | |
| `capital_saved_usd`, `effectiveness` | | Capital removed, and as a share of base capital |
| `efficiency` | | Capital saved per USD of annual hedge cost |
| `saved_per_mm_notional_usd` | | Capital saved per USD 1 mm of hedge notional |

**Noise rule (standard 1.3).** `paired_intervals.py` simulates every Student-t run again — the
assumption scenarios, `gaussian_limit` and every manifest book — and pairs it with its base on the
same 1,000,000 scenarios: 200 bootstrap samples of scenario indices (seed 773), the same indices for
both runs, the 2.5% and 97.5% quantiles of scenario minus base. It reads the Gaussian base for
`gaussian_limit`; Pair B runs `--models GAUSS` for the Gaussian runs, and each model's rows are
kept when the other is rerun. The code is in that script, not in `core/`. It checks each re-simulated VaR and
ES against the results file first, and `compare_models.py` uses an interval only when they match.
`paired_intervals.csv` has `diff_ci_lo_usd`, `diff_ci_hi_usd` and `noise` for VaR and the same with
`es_` for ES; `compare_models.py` copies them into `change_in_capital.csv` and
`hedge_comparison.csv`. SA is deterministic and gets no label.

**Hedge table (standard 3.6).** `compare_models.py` writes `hedge_comparison.csv`, one row per
package and method: hedged capital, capital saved with its paired interval and noise label,
effectiveness in %, annual cost and quote mix from `books/hedge_costs.csv`, efficiency (indicative),
capital saved per USD 1mm of protection, and the same figures on ES for the copulas. Ranks are within
each method: (a), (b) and (c) at equal notional (`rank_equal_notional`), and (a) with the two
`_eqcost` books at equal cost (`rank_equal_cost`); (a-SA), at USD 50mm, sits beside (a) unranked.
`hedge_ranking.csv` sets the methods' orders side by side, which is the finding the report needs.
`hedge_effectiveness.png` draws effectiveness with each package's rank.

**Which methods the book comparison uses.** `BOOK_MODELS` at the top of `compare_models.py` sets
the methods compared on the stress books and hedges. It is `["SA", "GAUSS", "T"]`, so the tables,
the ranking and both charts compare all three; the base book and assumption scenarios compare
every method that has results either way.

The labels of the assumption scenarios (`base`, `lgd75`, `load_*`, `nu_*`) are reserved, and
every new label needs a display name in `STRESS_LABELS` in `compare_models.py`.

## Degrees of freedom ν

`data_v1/nu_estimate.csv` is in **key-value** form, not a one-row parameter table:

```python
import pandas as pd
nu_values = pd.read_csv(ROOT / "data_v1/nu_estimate.csv", index_col=0).iloc[:, 0]
nu = float(nu_values.loc["nu_hat"])   # 9.552036, 95% interval [9.098, 10.053]
```

## Results

1,000,000 scenarios per run, seed 772, USD millions. Capital is the 99.9% VaR for the copulas and
K_SA for the standardised approach.

| Scenario | ν | SA | Gaussian VaR | Student-t VaR | t / Gaussian | Gaussian / SA | t / SA | Gaussian ES | Student-t ES |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `base` | 9.552 | 76.540 | 71.368 | 115.776 | 1.62 | 0.93 | 1.51 | 94.830 | 163.310 |
| `lgd75` | 9.552 | 76.540 | 90.868 | 147.719 | 1.63 | 1.19 | 1.93 | 120.843 | 208.536 |
| `load_up25` | 9.552 | 76.540 | 114.977 | 153.406 | 1.33 | 1.50 | 2.00 | 159.237 | 222.376 |
| `load_down25` | 9.552 | 76.540 | 43.972 | 88.483 | 2.01 | 0.57 | 1.16 | 54.653 | 119.357 |
| `load_2020` | 9.552 | 76.540 | 146.460 | 185.457 | 1.27 | 1.91 | 2.42 | 205.584 | 267.221 |

The standardised charge is the same in every row: these scenarios change copula assumptions only.
`lgd75` is the like-for-like comparison on loss severity, because SA always applies a 75% LGD to
senior debt while the copula base case uses 60%; on equal LGD, Gaussian capital is 1.19 times SA
and Student-t 1.93 times.

The ν sweep on the base book:

| ν | 99.9% VaR | 99.9% ES | ES / VaR | VaR / Gaussian |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 165.093 | 234.631 | 1.421 | 2.31 |
| 8 | 126.269 | 175.660 | 1.391 | 1.77 |
| 9.552 (estimate) | 115.776 | 163.310 | 1.411 | 1.62 |
| 15 | 100.890 | 139.144 | 1.379 | 1.41 |
| 30 | 86.399 | 118.914 | 1.376 | 1.21 |
| ∞ (Gaussian) | 71.368 | 94.830 | 1.329 | 1.00 |

The baseline bootstrap 95% intervals are [112.123, 118.139] for VaR and [158.382, 167.163] for ES.
They were produced on Linux with Python 3.13.18 / numpy 2.5.3 / pandas 3.0.5 / scipy 1.18.1
(`results/run_environment_T.json`). The VaR and ES of every Student-t scenario reproduce exactly
on macOS (Anaconda Python 3.13, 2026-11-11, `MF772_SLOW=1 ... tests.test_regression`); the
bootstrap intervals, like the Gaussian ones, are not expected to.

### Against the standardised charge, by block

Copula contributions are ES allocations and add up to ES; SA contributions add up to K_SA. To put
both on one scale, each copula's contributions are multiplied by its own VaR / ES (0.753 Gaussian,
0.709 Student-t), so they add up to that model's capital. All copula-to-SA ratios in
`comparison_by_block.csv` and `comparison_by_rating.csv` use this capital scale.

| Block, USD millions | SA | Gaussian | Student-t | Gaussian / SA | t / SA |
| --- | ---: | ---: | ---: | ---: | ---: |
| IG bond book | 20.234 | 20.409 | 43.137 | 1.01 | 2.13 |
| HY bond book | 55.765 | 43.408 | 64.359 | 0.78 | 1.15 |
| Financials CDS block | 3.829 | 9.631 | 12.764 | 2.52 | 3.33 |
| CDS-bond basis | −3.288 | −2.080 | −4.484 | | |
| **Total** | **76.540** | **71.368** | **115.776** | **0.93** | **1.51** |

- **IG is where the Student-t and SA disagree most.** SA and the Gaussian copula agree on the IG
  book almost exactly (20.2 and 20.4); Student-t puts more than twice as much there. Low PDs are
  what the shared scale magnifies most.
- **SA is heaviest on HY**, where its 15% and 30% risk weights exceed what either copula needs.
- **Financials are where SA is lightest**: one corporate bucket, no sector concentration, against a
  copula sector factor that makes banks and insurers default together.
- **By rating notch** (`ratio_by_rating.png`), copula capital rises relative to SA within each
  risk-weight band and falls back where the weight steps up, e.g. Gaussian 0.93 at BBB+ to 1.69
  at BBB−, then 0.54 at BB+. One weight covers PDs that differ by a factor of about three.



What the Student-t numbers say:

- **Same PDs, same correlations, 62% more capital.** Expected loss is unchanged (3.12 against a
  target of 3.13); the copula only changes how often defaults happen together.
- **The gap is in the tail.** At 90% confidence the Student-t VaR is slightly lower, the two
  cross between 90% and 95%, and the ratio is 1.62 at 99.9% and 1.78 at 99.99%. At least 20 book
  names defaulting in one year is 6.6 times as likely as under Gaussian
  (`default_counts_base.csv`, `tail_profile_base.csv`).
- **Investment grade carries most of the increase.** The IG bond book's ES contribution rises 2.24
  times, the HY book's 1.57 times; by rating the multiple runs from 2.9 for A down to 1.25 for B−
  (`comparison_by_rating.csv`). A low PD is magnified most by the shared scale.
- **Tail dependence does not go through the loadings.** With loadings cut by 25%, Gaussian capital
  falls 38% and Student-t capital only 24%, so the ratio rises to 2.0. On a low-correlation book
  the choice of copula matters more, not less.

### Week 3 stress books

Change in capital against each method's own base, USD millions (% of that base), 1,000,000
scenarios, seed 772. † = within simulation noise: the paired 95% interval of the change includes
zero. Every interval is in `change_in_capital.csv`. The SA column is Pair A's run; Pair B's Gaussian
book runs are in `change_in_capital.csv` beside them.

| Stress book | SA | Student-t VaR | Student-t ES |
| --- | ---: | ---: | ---: |
| `fallen_angel` | +7.888 (+10.3%) | +1.792 (+1.5%) | +2.263 (+1.4%) |
| `conc_len_05pct` | -1.295 (-1.7%) | +0.072 (+0.1%)† | +0.714 (+0.4%) |
| `conc_len_10pct` | -2.914 (-3.8%) | +2.908 (+2.5%) | +4.988 (+3.1%) |
| `conc_len_20pct` | -6.149 (-8.0%) | +26.698 (+23.1%) | +29.966 (+18.3%) |
| `conc_bby_05pct` | -1.561 (-2.0%) | -2.871 (-2.5%) | -2.036 (-1.2%) |
| `conc_bby_10pct` | -3.511 (-4.6%) | -4.130 (-3.6%) | -3.099 (-1.9%) |
| `conc_bby_20pct` | -7.410 (-9.7%) | +1.378 (+1.2%)† | +4.183 (+2.6%) |
| `conc_sector_x2` | +8.340 (+10.9%) | +9.905 (+8.6%) | +11.920 (+7.3%) |

### Week 4 hedges

Capital saved against each method's own unhedged base, USD millions (% of that base). Ranks are
within each method: (a), (b), (c) at equal notional, and (a) with the two `_eqcost` books at equal
cost, where (a) is also rank 1; (a-SA), at USD 50mm, is unranked. Every Student-t saving excludes
zero. Annual costs and efficiency are in `hedge_comparison.csv`.

| Package | Notional | SA saved | Student-t saved | Student-t 95% paired interval | Student-t ES saved | Rank SA / t |
| --- | ---: | ---: | ---: | --- | ---: | :---: |
| `hedge_a` | 60.0 | 11.428 (14.9%) | 20.503 (17.7%) | [18.485, 21.413] | 24.895 (15.2%) | 1 / 1 |
| `hedge_b` | 60.0 | 10.073 (13.2%) | 14.358 (12.4%) | [12.838, 15.275] | 17.856 (10.9%) | 2 / 2 |
| `hedge_c` | 60.0 | 5.487 (7.2%) | 8.381 (7.2%) | [7.512, 8.602] | 10.765 (6.6%) | 3 / 3 |
| `hedge_a_sa` | 50.0 | 11.534 (15.1%) | 13.517 (11.7%) | [12.104, 14.574] | 15.755 (9.6%) | – / – |
| `hedge_b_eqcost` | 46.3 | 7.881 (10.3%) | 11.339 (9.8%) | [9.815, 11.900] | 13.940 (8.5%) | 2 / 2 |
| `hedge_c_eqcost` | 52.8 | 4.841 (6.3%) | 7.442 (6.4%) | [6.549, 7.635] | 9.474 (5.8%) | 3 / 3 |

- **SA and Student-t rank the packages the same way, (a) > (b) > (c),** at equal notional and at
  equal cost (`hedge_ranking.csv`); Student-t gives the same order on ES.
- **Student-t saves more capital in USD than SA for every package.** As a share of each method's
  own base, (a) saves more under Student-t (17.7% against 14.9%), (b) and (a-SA) save less (12.4%
  against 13.2%, and 11.7% against 15.1%), and the index package saves 7.2% under both.
- Explaining these numbers is open (see Open items).

### Checks added after the professor's meeting (27 Nov)

**Rating-neutral concentration** (`conc_len_20pct_bbbfund`, `conc_bby_20pct_bbbfund`). The published
concentration books fund the 20% name from all 99 other bonds, so the bond book's average risk
weight falls from 11.2% to 10.2% and SA falls with it. These two books take the extra USD 190mm only
from the 39 other bonds at the target's SA risk weight (6%; VZ left out to keep its basis package
flat), so average RW stays at 11.2% and only concentration changes. Student-t, USD millions
(paired intervals exclude zero for VaR and ES):

| Book | Student-t VaR | Change | Student-t ES | Change |
| --- | ---: | ---: | ---: | ---: |
| `conc_len_20pct` (pro rata, published) | 142.475 | +26.698 (+23.1%) | 193.276 | +29.966 (+18.3%) |
| `conc_len_20pct_bbbfund` | 147.832 | +32.056 (+27.7%) | 199.681 | +36.371 (+22.3%) |
| `conc_bby_20pct` (pro rata, published) | 117.154 | +1.378 (+1.2%)† | 167.493 | +4.183 (+2.6%) |
| `conc_bby_20pct_bbbfund` | 123.199 | +7.422 (+6.4%) | 173.756 | +10.447 (+6.4%) |

SA moves +0.7% and −1.0% (bond prices only); Gaussian VaR +71.0% and +32.4%, ES +54.0% and
+23.9%, every Gaussian interval excluding zero. All three methods are in `results/` (27 Nov, with
Pairs A and B's agreement; see `run_log.md`).

**Random-book selection check** (`random_books.py`). The 20 control books of
`data_v1/book_random.csv` keep the published book's sector × rating slots and draw the names at
random. Each is built with the published rules (`build_book()` must rebuild `portfolio.csv` from
the published bond list first) and priced on the base run's scenarios. Student-t: published VaR
115.776 against a random range of 113.851 to 118.387 (median 116.268; published ranks 8th of 21);
ES 163.310 against 162.521 to 167.336. SA: 76.540 against 76.422 to 77.318; Gaussian: 71.368
against 70.103 to 73.578. The method ratios barely move (Student-t / Gaussian 1.622 against 1.602
to 1.660). Under every method the published book is inside the random range, within 0.7% of the
random median: picking the most liquid names did not tilt capital. The check tests the liquidity
choice within cells, not the eligibility screen, which applies to every book.

## Validation

`validate_t.py` writes `validation_T_checks.csv`, `validation_T_pd.csv` and
`validation_T_tail_dependence.csv`. All checks pass; they test the simulation, not the economic
accuracy of the inputs.

| Check | Result |
| --- | --- |
| PDs unchanged: 225 issuers, 200,000 scenarios | Largest \|z\| 3.23, limit 6 |
| Latent correlation matrix unchanged by the shared scale | Largest error 0.014, limit 0.03 |
| ν = 1,000 against Gaussian, same seed, 1,000,000 scenarios | VaR 71.424, ES 95.626, within 2% |
| ν = 1,000,000 against Gaussian | VaR 71.369, ES 94.781 against 71.368 / 94.830, within 0.5% |
| Joint tail probability of a pair against numerical integration | Largest \|z\| 1.98, limit 4 |
| ES / VaR larger than Gaussian | 1.411 against 1.329 |
| P(at least 20 book defaults) larger than Gaussian | 0.127% against 0.019% |
| Expected loss equal to Gaussian | 3.115 against 3.135, within 2% |
| t-Vasicek uniform pool, asymptotic and 1,000 names | 0.1714 and 0.1722 against 0.1756 |
| Ten-name book end to end, ES allocation additive | Error below 1e-8 USD |

The pair check and the t-Vasicek check compare the engine with values obtained by numerical
integration, with no simulation on the reference side. The lower tail dependence coefficient at
ν̂ is 0.029 for ρ = 0.25 and 0.047 for ρ = 0.35, about the book's cross-sector and same-sector
median correlations; at a tail level of 0.1% the joint probability of a pair is already 5.8 times
(ρ = 0.25) the Gaussian one.

The unit tests (`tests/test_copula.py::StudentTTests`) cover the deterministic rules: the shared
scale, closed-form t quantiles, batch-size independence, the Gaussian limit and input checks.
`tests/test_regression.py` pins every number in the two tables above.

## Output files

All in `results/`, next to the Gaussian files.

| File | Contents |
| --- | --- |
| `results_T_<scenario>.csv`, `_issuers.csv`, `_blocks.csv` | Same three tables as Part B, per scenario |
| `t_summary.csv` | Every Student-t scenario of the last run, in one table |
| `convergence_T_base.csv` and `.png` | VaR and ES over prefixes of the same simulation |
| `run_environment_T.json` | Interpreter and library versions, seed, ν per scenario, input SHA-256 |
| `validation_T_*.csv` | The validation tables above |
| `tail_profile_base.csv`, `default_counts_base.csv` | Gaussian against Student-t in the tail of the base book |
| `results.csv` | Every model's one-row summaries in one long table |
| `comparison_models.csv` | Capital by scenario and model, with ratios |
| `change_in_capital.csv` | Change in VaR and ES against each model's own base, with the paired interval and noise label for the copulas; the data behind the tornado chart |
| `nu_sweep.csv`, `nu_sweep_T.png` | The ν sweep |
| `comparison_by_rating.csv`, `comparison_by_block.csv` | Contributions by rating notch and by block: each engine's own (`*_contribution_usd`) and on the capital scale (`*_capital_usd`), with copula / SA ratios on the capital scale |
| `baseline_by_block.png`, `ratio_by_rating.png` | The three methods by block (SA at 75% LGD, copulas at 60%, said on the chart), and copula / SA by rating notch |
| `comparison_by_block_lgd75.csv`, `baseline_by_block_lgd75.png` | The same split like for like: the copulas' `lgd75` runs against SA |
| `top_issuers_GAUSS_vs_T.csv`, `top_issuers_T_base.png` | The ten largest Student-t tail contributors |
| `tail_dependence_T_base.png` | Default-count and VaR-by-confidence comparison |
| `tornado.png` | Change in capital, in % of each method's own base (S5), for every assumption scenario and stress book; changes within simulation noise faded |
| `tornado_es.png` | The same for the copulas' 99.9% ES (CVaR), with the ES noise labels; SA has no ES |
| `random_books_<MODEL>.csv`, `random_books_summary.csv`, `random_books.png` | The random-book selection check, per method and summarised |
| `experiments.csv` | One row per stress book or hedge and model, from `run_experiments.py` |
| `paired_intervals.csv` | Paired-difference intervals and noise labels for every copula change, from `paired_intervals.py` |
| `hedge_comparison.csv`, `hedge_ranking.csv`, `hedge_effectiveness.png` | The hedge table, the three methods' hedge orders, and its chart |

`compare_models.py` simulates nothing. It reads whichever `results_<MODEL>_<scenario>.csv` exist,
and leaves out of the comparisons any copula run with another seed or scenario count.

## Open items

- **Official numbers on B2's machine** (standard 1.2): rerun the slow regression test there, then
  `run_experiments.py`, `paired_intervals.py` and `compare_models.py`. VaR and ES reproduce across
  platforms, so the numbers here should come back to the last decimal; the bootstrap and paired
  intervals are quoted with the environment that produced them.
- **Explain the Student-t results** for every stress book and hedge (Person 2 of Pair C).
- **Modelling assumptions to state in the report:** one scale shared by all issuers (no grouped
  t), symmetric tails, and a ν estimated from weekly equity returns applied to one-year default
  dependence.

## Data discipline

`data_v1/` is a published read-only snapshot. Do not edit its CSVs.
