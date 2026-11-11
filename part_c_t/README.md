# Part C — Student-t copula

Part C is implemented: the Student-t model runs through the shared engine, the base book and the
ν sweep have 1,000,000-scenario results in `results/`, and the validation checks pass. With Part A
in, the baseline compares all three methods, and `run_experiments.py` sends each week 3 stress book
and each week 4 hedge through all three engines as soon as Pair A has built them.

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
| `experiments_manifest.csv` | Template listing the books for `run_experiments.py`; Pair A fills it in |
| `compare_models.py` | Merges every model's results into comparison tables and the shared figures |
| `Student_t_Copula_Exploration.ipynb` | Step-by-step notebook with derivations and stored output |

## Running it

From the repository root:

```powershell
python part_c_t/run_t.py                     # base book at the estimated nu
python part_c_t/run_t.py --scenario all      # Part B's five scenarios at nu_hat, then the nu sweep
python part_c_t/run_t.py --scenario sweep    # base, nu_4, nu_8, nu_15, nu_30
python part_c_t/validate_t.py                # the checks below, about 30 seconds
python part_c_t/run_experiments.py --manifest part_c_t/experiments_manifest.csv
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

### Stress books and hedges: `run_experiments.py`

The week 3 stress books and the week 4 hedges go through **all three engines in one command**.
Each experiment is a row of a manifest:

```csv
label,kind,positions,universe,add_positions,hedge_cost_usd,description
fallen_angels,stress,,books/fallen_angel_universe.csv,,,five BBB- names to BB+
conc_single_20pct,stress,books/conc_single_20pct.csv,,,,one name from 1% to 20% of notional
hedge_a,hedge,,,books/hedge_a.csv,1250000,matching protection on the top five names
```

| Column | Meaning |
| --- | --- |
| `kind` | `stress` replaces the base book; `hedge` adds rows to it |
| `positions` | Stress: the whole position file of the scenario book |
| `universe` | Stress: a changed universe, e.g. downgraded names. `rw_sa` and `pd_1y` must move with `rating_final`; the runner refuses a stale risk weight |
| `add_positions` | Hedge: only the hedge rows. Index hedges already split by `core.decompose_index`; every row needs a `maturity` |
| `hedge_cost_usd` | Hedge cost in USD, the denominator of efficiency (optional) |

Paths are relative to the repository root; lines starting with `#` are ignored.

```bash
python part_c_t/run_experiments.py --manifest part_c_t/experiments_manifest.csv
python part_c_t/run_experiments.py --label hedge_a --kind hedge --add-positions books/hedge_a.csv
python part_c_t/compare_models.py
```

Each experiment writes `results_<MODEL>_<label>*.csv` for SA, Gaussian and Student-t (at ν̂), with
the same seed and scenario count as the base runs, so a change in capital is the change in the book
and not simulation noise. The runner refuses to compare against a base run made with other
settings. `experiments.csv` then holds one row per experiment and model:

| Column | Stress books and hedges | Hedges only |
| --- | --- | --- |
| `capital_usd`, `base_capital_usd`, `change_usd`, `change_pct` | Capital and its change against that model's base book | |
| `capital_saved_usd`, `effectiveness` | | Capital removed, and as a share of base capital |
| `efficiency` | | Capital saved per USD of hedge cost |
| `saved_per_mm_notional_usd` | | Capital saved per USD 1 mm of hedge notional |
| `rank_in_model` | | Rank by capital saved within each method: do the methods agree? |

`compare_models.py` adds the stress books to the tornado chart and draws
`hedge_effectiveness.png` from the hedges. A full manifest run takes about 20 seconds per book.
The labels of the assumption scenarios (`base`, `lgd75`, `load_*`, `nu_*`) are reserved.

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
| `comparison_by_rating.csv`, `comparison_by_block.csv` | Contributions by rating notch and by block: each engine's own (`*_contribution_usd`) and on the capital scale (`*_capital_usd`), with copula / SA ratios on the capital scale |
| `baseline_by_block.png`, `ratio_by_rating.png` | The three methods by block, and copula / SA by rating notch |
| `top_issuers_GAUSS_vs_T.csv`, `top_issuers_T_base.png` | The ten largest Student-t tail contributors |
| `tail_dependence_T_base.png` | Default-count and VaR-by-confidence comparison |
| `tornado_draft.png` | Change in capital for every assumption scenario and stress book run so far |
| `experiments.csv`, `hedges.csv`, `hedge_effectiveness.png` | Written once `run_experiments.py` has run a book |

`compare_models.py` simulates nothing. It reads whichever `results_<MODEL>_<scenario>.csv` exist,
and leaves out of the comparisons any copula run with another seed or scenario count.

## Open items

- **Stress books and hedges from Pair A** (weeks 3–4). Once their files exist, list them in
  `experiments_manifest.csv` and run `run_experiments.py`, then `compare_models.py`. The tornado
  chart and the hedge table fill themselves in.
- **The overlap of the copula and SA top-five lists** is Pair A's task; the per-issuer tables it
  needs are `results_<MODEL>_base_issuers.csv` (`incremental_var_usd` for the copulas,
  `contribution_usd` for SA).
- **Modelling assumptions to state in the report:** one scale shared by all issuers (no grouped
  t), symmetric tails, and a ν estimated from weekly equity returns applied to one-year default
  dependence.

## Data discipline

`data_v1/` is a published read-only snapshot. Do not edit its CSVs.
