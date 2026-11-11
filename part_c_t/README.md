# Part C — Student-t copula

Part C is implemented: the Student-t model runs through the shared engine, the base book and the
ν sweep have 1,000,000-scenario results in `results/`, and the validation checks pass.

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
| `compare_models.py` | Merges every model's results into comparison tables and the shared figures |
| `Student_t_Copula_Exploration.ipynb` | Step-by-step notebook with derivations and stored output |

## Running it

From the repository root:

```powershell
python part_c_t/run_t.py                     # base book at the estimated nu
python part_c_t/run_t.py --scenario all      # Part B's five scenarios at nu_hat, then the nu sweep
python part_c_t/run_t.py --scenario sweep    # base, nu_4, nu_8, nu_15, nu_30
python part_c_t/validate_t.py                # the checks below, about 30 seconds
python part_c_t/compare_models.py            # tables and figures from whatever is in results/
```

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

### A scenario book from Pair A

A concentration, fallen-angel or hedge book goes in with `--positions`, a changed universe (new
PDs after a downgrade) with `--universe`. Both need `--label`, which names the scenario, so the
run cannot overwrite the base-book files:

```powershell
python part_c_t/run_t.py --positions path/to/hedge_a.csv --label hedge_a
python part_c_t/run_t.py --universe path/to/fallen_angel_universe.csv --label fallen_angel
```

## Degrees of freedom ν

`data_v1/nu_estimate.csv` is in **key-value** form, not a one-row parameter table:

```python
import pandas as pd
nu_values = pd.read_csv(ROOT / "data_v1/nu_estimate.csv", index_col=0).iloc[:, 0]
nu = float(nu_values.loc["nu_hat"])   # 9.552036, 95% interval [9.098, 10.053]
```

## Results

1,000,000 scenarios per run, seed 772, USD millions. Capital is the 99.9% VaR.

| Scenario | ν | Gaussian VaR | Student-t VaR | t / Gaussian | Gaussian ES | Student-t ES | t / Gaussian |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `base` | 9.552 | 71.368 | 115.776 | 1.62 | 94.830 | 163.310 | 1.72 |
| `lgd75` | 9.552 | 90.868 | 147.719 | 1.63 | 120.843 | 208.536 | 1.73 |
| `load_up25` | 9.552 | 114.977 | 153.406 | 1.33 | 159.237 | 222.376 | 1.40 |
| `load_down25` | 9.552 | 43.972 | 88.483 | 2.01 | 54.653 | 119.357 | 2.18 |
| `load_2020` | 9.552 | 146.460 | 185.457 | 1.27 | 205.584 | 267.221 | 1.30 |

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
(`results/run_environment_T.json`) and, like the Gaussian intervals, are not expected to reproduce
on another platform.

What the numbers say:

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
| `change_in_capital.csv` | Change against each model's own base; the data behind the tornado chart |
| `nu_sweep.csv`, `nu_sweep_T.png` | The ν sweep |
| `comparison_by_rating.csv`, `comparison_by_block.csv` | ES contribution by rating notch and by block |
| `top_issuers_GAUSS_vs_T.csv`, `top_issuers_T_base.png` | The ten largest Student-t tail contributors |
| `tail_dependence_T_base.png` | Default-count and VaR-by-confidence comparison |
| `tornado_draft.png` | Draft tornado chart of the stress tests run so far |

`compare_models.py` simulates nothing. It reads whichever `results_<MODEL>_<scenario>.csv` exist,
so the standardised charge joins `results.csv`, `comparison_models.csv`, the rating table (as the
copula-to-standardised ratio) and the tornado chart as soon as Pair A writes
`results_SA_<scenario>.csv` and `results_SA_base_issuers.csv`. Summaries from another seed or
scenario count are left out of the comparisons.

## Open items

- **No standardised-approach results yet**, so the baseline table and the ratio by rating notch
  have no SA column. Nothing here needs to change when they arrive.
- **One experiment runner for all three engines** waits for `part_a_sa/run_sa.py`. Until then a
  scenario book goes through each copula with its own runner, as shown above.
- **The Student-t numbers have been produced on one platform.** The Gaussian VaR and ES reproduce
  on Windows, macOS and Linux; Student-t adds one chi-square stream. On another machine run
  `MF772_SLOW=1 python -m unittest tests.test_regression` before quoting the numbers.
- **Modelling assumptions to state in the report:** one scale shared by all issuers (no grouped
  t), symmetric tails, and a ν estimated from weekly equity returns applied to one-year default
  dependence.

## Data discipline

`data_v1/` is a published read-only snapshot. Do not edit its CSVs.
