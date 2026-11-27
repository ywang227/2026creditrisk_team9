# Pair C run log

One entry per run session: where it ran, what was run, and every number it produced. Numbers for
another pair's method go here, never into `results/`, so that pair can check them against its own
runs. USD millions, 1,000,000 scenarios, seed 772, 99.9%, copula recovery 40% unless stated.
"Paired 95% interval" is the noise rule of standard v2.0, section 1.3 (200 samples of scenario
indices, seed 773, the same indices for the run and its base); a change is real only if its
interval excludes zero.

## 2026-11-24 — Student-t stress books and hedges; Gaussian numbers for Pair B

**Where.** Claude's workspace, not B2's machine: Linux x86_64, Python 3.13.18, numpy 2.5.3,
pandas 3.0.5, scipy 1.18.1, matplotlib 3.11.2. This is the environment that produced the published
Student-t numbers. Inputs: `data_v1/` (universe.csv sha256 d524c910…, portfolio.csv 85397583…,
nu_estimate.csv 734d3d63…) and `books/` exactly as uploaded on 20 Nov.

**Checks before any run.** `python -m unittest discover -s tests` passed, and
`MF772_SLOW=1 python -m unittest tests.test_regression` reproduced the pinned base VaR and ES for
GAUSS and T.

**Commands.**

```bash
python part_c_t/run_experiments.py --manifest part_c_t/experiments_manifest.csv   # all three engines, once
python part_c_t/paired_intervals.py --models GAUSS T                              # once
python part_c_t/compare_models.py
```

Afterwards the Gaussian book files were taken out of `results/` and are listed only below, the SA
book files were put back exactly as uploaded (the rerun had reproduced every SA number; only
`run_utc` differed), and the Gaussian rows were taken out of `experiments.csv` and
`paired_intervals.csv`. From now on Pair C runs `--models T` only.

**Checks after.** The Student-t stress results reproduce the earlier Windows run in
`results/student_t_stress/` to within 1e-7 USD in VaR, ES and every issuer contribution, and the new
paired intervals reproduce its `paired_stress_rerun.csv` to within 1e-7 USD with identical labels;
that subfolder was then retired. An independent route,
`python part_c_t/run_t.py --positions books/hedge_a.csv --label hedge_a --output-dir results/check`,
gives Student-t `hedge_a` VaR 95.274 and ES 138.415, the runner's numbers to three decimals.

### Gaussian copula — for Pair B to check (not in `results/`)

Base used: VaR 71.368, ES 94.830, Pair B's published
`results_GAUSS_base.csv`, which was read and not changed.

**Stress books**

| Book | Capital (VaR) | Change | % of base | Paired 95% interval | Label | ES | ES change | ES label |
| --- | ---: | ---: | ---: | --- | --- | ---: | ---: | --- |
| `fallen_angel` | 72.483 | +1.115 | +1.6% | [+0.709, +1.546] | excludes zero | 96.302 | +1.472 | excludes zero |
| `conc_len_05pct` | 70.730 | -0.638 | -0.9% | [-1.151, +0.045] | within simulation noise | 94.764 | -0.066 | within simulation noise |
| `conc_len_10pct` | 76.398 | +5.030 | +7.0% | [+3.674, +6.016] | excludes zero | 101.019 | +6.188 | excludes zero |
| `conc_len_20pct` | 120.846 | +49.477 | +69.3% | [+47.845, +50.682] | excludes zero | 142.420 | +47.589 | excludes zero |
| `conc_bby_05pct` | 69.790 | -1.578 | -2.2% | [-2.069, -1.060] | excludes zero | 92.875 | -1.956 | excludes zero |
| `conc_bby_10pct` | 69.922 | -1.446 | -2.0% | [-2.258, -0.407] | excludes zero | 93.020 | -1.810 | excludes zero |
| `conc_bby_20pct` | 88.744 | +17.376 | +24.3% | [+13.238, +23.269] | excludes zero | 113.920 | +19.090 | excludes zero |
| `conc_sector_x2` | 80.055 | +8.687 | +12.2% | [+7.627, +9.638] | excludes zero | 105.438 | +10.607 | excludes zero |

**Hedges.** Annual costs from `books/hedge_costs.csv`; ranks within the Gaussian method, (a), (b),
(c) at equal notional and (a) with the `_eqcost` books at equal cost, where (a) is also rank 1.

| Package | Notional | Hedged capital | Saved | Saved, 95% interval | Effectiveness | Efficiency (indicative) | Rank | ES saved |
| --- | ---: | ---: | ---: | --- | ---: | ---: | :---: | ---: |
| `hedge_a` | 60.000 | 54.480 | 16.889 | [16.150, 17.647] | 23.7% | 20.93 | 1 | 20.288 |
| `hedge_b` | 60.000 | 61.486 | 9.882 | [9.152, 10.372] | 13.8% | 9.45 | 2 | 11.773 |
| `hedge_c` | 60.000 | 66.398 | 4.970 | [4.656, 5.199] | 7.0% | 5.42 | 3 | 6.260 |
| `hedge_a_sa` | 50.000 | 61.339 | 10.029 | [9.360, 10.604] | 14.1% | 9.32 | – | 10.461 |
| `hedge_b_eqcost` | 46.280 | 63.434 | 7.934 | [7.294, 8.587] | 11.1% | 9.83 | 2 | 9.344 |
| `hedge_c_eqcost` | 52.793 | 66.980 | 4.388 | [4.085, 4.573] | 6.1% | 5.44 | 3 | 5.510 |

Gaussian hedge order: (a) > (b) > (c) at equal notional and at equal cost, on VaR and on ES.

**Paired intervals on Pair B's published assumption scenarios** (their results files were only
read; the re-simulated VaR and ES matched each file exactly):

| Scenario | VaR | Change | Paired 95% interval | Label | ES | ES change | ES label |
| --- | ---: | ---: | --- | --- | ---: | ---: | --- |
| `lgd75` | 90.868 | +19.500 | [+19.060, +19.881] | excludes zero | 120.843 | +26.013 | excludes zero |
| `load_up25` | 114.977 | +43.609 | [+41.926, +45.527] | excludes zero | 159.237 | +64.406 | excludes zero |
| `load_down25` | 43.972 | -27.396 | [-28.271, -26.189] | excludes zero | 54.653 | -40.177 | excludes zero |
| `load_2020` | 146.460 | +75.092 | [+73.141, +77.855] | excludes zero | 205.584 | +110.753 | excludes zero |

To reproduce on their side without touching `results/`:

```bash
python part_c_t/run_experiments.py --manifest part_c_t/experiments_manifest.csv --models GAUSS --output-dir results/check
python part_c_t/paired_intervals.py --models GAUSS --results-dir results/check   # books only; ~5 min
```

Two Gaussian rows stand out against Student-t and are worth a look: `conc_len_20pct` (+69.3%
against +23.1%) and `conc_bby_20pct` (+24.3% against +1.2%, which is within noise under Student-t).

### Student-t copula — Pair C (in `results/`)

Base: VaR 115.776, ES 163.310, ν = 9.552.

**Stress books**

| Book | Capital (VaR) | Change | % of base | Paired 95% interval | Label | ES | ES change | ES label |
| --- | ---: | ---: | ---: | --- | --- | ---: | ---: | --- |
| `fallen_angel` | 117.569 | +1.792 | +1.5% | [+1.310, +3.072] | excludes zero | 165.572 | +2.263 | excludes zero |
| `conc_len_05pct` | 115.849 | +0.072 | +0.1% | [-0.936, +1.773] | within simulation noise | 164.024 | +0.714 | excludes zero |
| `conc_len_10pct` | 118.685 | +2.908 | +2.5% | [+1.412, +5.460] | excludes zero | 168.298 | +4.988 | excludes zero |
| `conc_len_20pct` | 142.475 | +26.698 | +23.1% | [+23.726, +29.830] | excludes zero | 193.276 | +29.966 | excludes zero |
| `conc_bby_05pct` | 112.906 | -2.871 | -2.5% | [-3.283, -1.179] | excludes zero | 161.274 | -2.036 | excludes zero |
| `conc_bby_10pct` | 111.647 | -4.130 | -3.6% | [-5.017, -2.289] | excludes zero | 160.211 | -3.099 | excludes zero |
| `conc_bby_20pct` | 117.154 | +1.378 | +1.2% | [-0.595, +4.687] | within simulation noise | 167.493 | +4.183 | excludes zero |
| `conc_sector_x2` | 125.681 | +9.905 | +8.6% | [+8.632, +11.543] | excludes zero | 175.229 | +11.920 | excludes zero |

**Hedges**

| Package | Notional | Hedged capital | Saved | Saved, 95% interval | Effectiveness | Efficiency (indicative) | Rank | ES saved |
| --- | ---: | ---: | ---: | --- | ---: | ---: | :---: | ---: |
| `hedge_a` | 60.000 | 95.274 | 20.503 | [18.485, 21.413] | 17.7% | 25.41 | 1 | 24.895 |
| `hedge_b` | 60.000 | 101.419 | 14.358 | [12.838, 15.275] | 12.4% | 13.73 | 2 | 17.856 |
| `hedge_c` | 60.000 | 107.395 | 8.381 | [7.512, 8.602] | 7.2% | 9.14 | 3 | 10.765 |
| `hedge_a_sa` | 50.000 | 102.259 | 13.517 | [12.104, 14.574] | 11.7% | 12.57 | – | 15.755 |
| `hedge_b_eqcost` | 46.280 | 104.437 | 11.339 | [9.815, 11.900] | 9.8% | 14.05 | 2 | 13.940 |
| `hedge_c_eqcost` | 52.793 | 108.335 | 7.442 | [6.549, 7.635] | 6.4% | 9.22 | 3 | 9.474 |

Student-t hedge order: (a) > (b) > (c) at equal notional and at equal cost, on VaR and on ES; the
same as SA. Every Student-t hedge saving excludes zero.

**Assumption scenarios and the ν sweep** (paired with the Student-t base):

| Scenario | VaR | Change | Paired 95% interval | Label | ES | ES change | ES label |
| --- | ---: | ---: | --- | --- | ---: | ---: | --- |
| `lgd75` | 147.719 | +31.943 | [+30.963, +33.002] | excludes zero | 208.536 | +45.226 | excludes zero |
| `load_up25` | 153.406 | +37.630 | [+35.808, +40.110] | excludes zero | 222.376 | +59.066 | excludes zero |
| `load_down25` | 88.483 | -27.293 | [-29.015, -24.860] | excludes zero | 119.357 | -43.952 | excludes zero |
| `load_2020` | 185.457 | +69.681 | [+67.091, +74.066] | excludes zero | 267.221 | +103.911 | excludes zero |
| `nu_4` | 165.093 | +49.317 | [+43.844, +54.810] | excludes zero | 234.631 | +71.321 | excludes zero |
| `nu_8` | 126.269 | +10.493 | [+5.049, +14.412] | excludes zero | 175.660 | +12.350 | excludes zero |
| `nu_15` | 100.890 | -14.887 | [-18.582, -11.082] | excludes zero | 139.144 | -24.166 | excludes zero |
| `nu_30` | 86.399 | -29.378 | [-33.128, -25.769] | excludes zero | 118.914 | -44.396 | excludes zero |

`gaussian_limit` (Gaussian base against Student-t base, same normals): change
-44.408, interval [-47.415, -41.215], excludes zero.

### SA — Pair A's runs (in `results/`, unchanged from the upload)

**Stress books**

| Book | Charge | Change | % of base |
| --- | ---: | ---: | ---: |
| `fallen_angel` | 84.428 | +7.888 | +10.3% |
| `conc_len_05pct` | 75.244 | -1.295 | -1.7% |
| `conc_len_10pct` | 73.626 | -2.914 | -3.8% |
| `conc_len_20pct` | 70.390 | -6.149 | -8.0% |
| `conc_bby_05pct` | 74.979 | -1.561 | -2.0% |
| `conc_bby_10pct` | 73.029 | -3.511 | -4.6% |
| `conc_bby_20pct` | 69.130 | -7.410 | -9.7% |
| `conc_sector_x2` | 84.880 | +8.340 | +10.9% |

**Hedges**

| Package | Notional | Hedged capital | Saved | Saved, 95% interval | Effectiveness | Efficiency (indicative) | Rank | ES saved |
| --- | ---: | ---: | ---: | --- | ---: | ---: | :---: | ---: |
| `hedge_a` | 60.000 | 65.112 | 11.428 |  | 14.9% | 14.16 | 1 |  |
| `hedge_b` | 60.000 | 66.467 | 10.073 |  | 13.2% | 9.63 | 2 |  |
| `hedge_c` | 60.000 | 71.053 | 5.487 |  | 7.2% | 5.98 | 3 |  |
| `hedge_a_sa` | 50.000 | 65.006 | 11.534 |  | 15.1% | 10.72 | – |  |
| `hedge_b_eqcost` | 46.280 | 68.659 | 7.881 |  | 10.3% | 9.77 | 2 |  |
| `hedge_c_eqcost` | 52.793 | 71.699 | 4.841 |  | 6.3% | 6.00 | 3 |  |

SA hedge order: (a) > (b) > (c) at equal notional and at equal cost. (a-SA) saves
11.534 with USD 50mm
against 11.428 for (a) with USD 60mm.

### Noted for other pairs (nothing changed in their files)

- Pair A: `books/README.md` still cites "Stress Test and Hedging Standard v1.2, sections 5–6" (now
  v2.0, parts 2–3), and its command list has no `books/build_hedges.py`.
- Pair B: `run_gauss.py` has no `--universe`/`--label` (standard, section 2.5). Book runs through
  `run_experiments.py --models GAUSS` do not need them.
- All: standard section 1.4 still describes book runs one runner at a time; in practice every book
  goes through `run_experiments.py`, then `paired_intervals.py`.

### Pair C code changed in this session

- `part_c_t/paired_intervals.py` (new): the noise rule, replacing `run_t_paired_stress.py`, with the
  same algorithm; Student-t by default.
- `part_c_t/compare_models.py`: paired intervals and ES changes in `change_in_capital.csv`;
  `hedge_comparison.csv`, `hedge_ranking.csv` and the hedge chart; `STRESS_LABELS` for every book;
  tornado in % of each method's base (S5), noise faded.
- `part_c_t/run_experiments.py`: `rank_in_model` removed (ranks live in `hedge_comparison.csv`);
  input paths written with `/` on every platform; docstring paths fixed.
- `compare_models.py`, later the same day: `BOOK_MODELS = ["SA", "T"]` sets the methods compared on
  the books, with the all-three line commented beneath it for when Pair B's Gaussian book runs
  arrive; `paired_intervals.py` has the same commented line for Gaussian noise labels.
- `tests/test_paired_intervals.py` (new) and `tests/test_experiments.py`; 74 tests pass.
- `core/`, `part_b_gauss/`, `part_a_sa/`, `books/` and `data_v1/`: unchanged.

## 2026-11-27 — Professor's suggestions: rating-neutral books, random-book check, figure fixes

**Where.** Claude's workspace, the same environment as 24 Nov: Linux x86_64, Python 3.13.18,
numpy 2.5.3, pandas 3.0.5, scipy 1.18.1, matplotlib 3.11.2. Code: the GitHub version uploaded on
26 Nov (`2026creditrisk_team9-main_4`); `data_v1/` and `books/` unchanged.

**Checks before any run.** `python -m unittest discover -s tests` passed (74 tests), and
`MF772_SLOW=1 python -m unittest tests.test_regression` reproduced the pinned base VaR and ES for
GAUSS and T.

**Commands (Student-t, written to `results/`).**

```bash
python part_c_t/build_rating_neutral_books.py
python part_c_t/run_experiments.py --manifest <the two bbbfund rows> --models T
python part_c_t/paired_intervals.py --labels conc_len_20pct_bbbfund conc_bby_20pct_bbbfund
python part_c_t/random_books.py
python part_c_t/compare_models.py
```

Running the whole manifest gives the same result; the two-row manifest only skips 14 reruns.

### Rating-neutral concentration (professor's suggestion, not in standard v2.0)

The published `conc_len_20pct` / `conc_bby_20pct` fund the 20% name from all 99 other bonds, so the
bond book's average SA risk weight falls (11.2% to 10.2%) along with its concentration. The new
books take the extra USD 190mm only from the 39 other bonds at the target's risk weight (6%; VZ
excluded so its basis package stays flat): average bond RW stays 11.20%, average bond PD 0.606%
(LEN) and 0.596% (BBY) against 0.606%, total notional USD 1,150mm.

Student-t, in `results/`:

| Book | VaR | Change | Paired 95% interval | ES | ES change | ES interval |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| `conc_len_20pct_bbbfund` | 147.832 | +32.056 (+27.7%) | [29.080, 35.365] | 199.681 | +36.371 (+22.3%) | [33.007, 39.012] |
| `conc_bby_20pct_bbbfund` | 123.199 | +7.422 (+6.4%) | [5.025, 10.456] | 173.756 | +10.447 (+6.4%) | [8.041, 13.007] |

**For Pair A (SA) and Pair B (Gaussian): not in `results/`.** Produced with
`run_experiments.py --models SA GAUSS --output-dir <check folder>` and
`paired_intervals.py --models GAUSS` on that folder. Reproduce with
`--manifest part_c_t/experiments_manifest.csv --models SA` (or `GAUSS`), which writes into `results/`.

| Book | SA charge | SA change | Gaussian VaR | Change | Paired 95% interval | Gaussian ES | ES change |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| `conc_len_20pct_bbbfund` | 77.048 | +0.508 (+0.7%) | 122.015 | +50.647 (+71.0%) | [48.926, 52.027] | 146.061 | +51.231 (+54.0%) |
| `conc_bby_20pct_bbbfund` | 75.767 | −0.773 (−1.0%) | 94.472 | +23.104 (+32.4%) | [19.600, 24.258] | 117.529 | +22.699 (+23.9%) |

SA moves only through bond prices (LEN 98.2, BBY 87.2, band average 93.7), since JTD per dollar is
0.75 + price/100 − 1 and every risk weight is unchanged.

### Random-book selection check

`random_books.py` builds the 20 control books of `data_v1/book_random.csv` (same sector × rating
slots, names drawn at random) with the published construction rules: the same 10-name financials
CDS block and 5 basis packages re-picked by the same rule. Fed the published bond list, the builder
reproduces `data_v1/portfolio.csv` in every column except `isin`; the script checks this on every
run. All books are priced on one default matrix per copula (seed 772, 1,000,000 scenarios), and the
published book reproduces `results_<MODEL>_base.csv` exactly.

Student-t, in `results/random_books_T.csv`: published VaR 115.776 against a random range of 113.851
to 118.387 (median 116.268, published 8th cheapest of 21); ES 163.310 against 162.521 to 167.336
(5th of 21).

**For Pair A and Pair B (not in `results/`; reproduce with `random_books.py --models SA` / `GAUSS`):**

| Measure | Published | Random min | Median | Max | Published rank of 21 |
| --- | ---: | ---: | ---: | ---: | ---: |
| SA charge | 76.540 | 76.422 | 76.870 | 77.318 | 4 |
| Gaussian VaR | 71.368 | 70.103 | 71.441 | 73.578 | 11 |
| Gaussian ES | 94.830 | 93.662 | 95.277 | 98.369 | 7 |
| Gaussian VaR / SA | 0.932 | 0.910 | 0.930 | 0.962 | 17 |
| Student-t VaR / SA | 1.513 | 1.490 | 1.511 | 1.548 | 13 |
| Student-t VaR / Gaussian VaR | 1.622 | 1.602 | 1.632 | 1.660 | 6 |

Under every method the published book sits inside the random range, within 0.7% of the random median.

### Noted for other pairs (nothing changed in their files)

- Pair A: in `part_a_sa/README.md` "Still to do", the item "Copula columns of the hedge table" can
  be ticked. `books/README.md` still cites standard v1.2 (noted 24 Nov). The example label
  `conc_single_20pct` in `part_a_sa/run_sa.py` (docstring) and `part_a_sa/README.md` should read
  `conc_len_20pct`.
- Data owner: `data_v1/README.md` uses the same `conc_single_20pct` example. The `isin` bug is
  `data_v1/scripts/build_portfolio.py` line 71, `isin=b.isin`, which writes the pandas method
  `Series.isin`; it should be `isin=b["isin"]`. Team decision 27 Nov: leave `data_v1/` unchanged
  before the freeze (no model reads the column, and regenerating it would change the input hashes
  every run recorded); fix it in the next data version. `random_books.py` already writes the right ISIN.
- All: the figures in `results/` come from two environments. `hedge_effectiveness.png` was last
  drawn where Inter is not installed (DejaVu Sans); the others are in Inter. Redraw every figure on
  one machine (`compare_models.py` and `random_books.py --summary-only`) before the deck.
- All: rerunning `run_experiments.py` or `paired_intervals.py` rewrites the existing rows of
  `experiments.csv` and `paired_intervals.csv`; under another pandas version some floats print with
  one digit fewer. The values are unchanged (checked to 1e-9 relative).

### Pair C code changed in this session

- `part_c_t/compare_models.py`: `tornado_draft.png` renamed `tornado.png`; new `tornado_es.png`
  (copula ES, ES noise labels); `baseline_by_block.png` states the LGD mismatch (SA 75%, copulas
  60%); new `comparison_by_block_lgd75.csv` and `baseline_by_block_lgd75.png` (like for like);
  `STRESS_LABELS` for the two new books. Every existing table is unchanged.
- `part_c_t/build_rating_neutral_books.py` and `part_c_t/extra_books/` (new); two rows added to
  `experiments_manifest.csv`. Imports Pair A's `scale_bonds` and `check_positions` without changing them.
- `part_c_t/random_books.py` (new).
- `tests/test_extra_checks.py` (new, 12 tests); 86 tests pass, plus the slow regression test.
- Shared docs: `README.md` (layout, test count), `CLAUDE.md` (layout, commands, test count,
  book methods), `part_c_t/README.md`.
- `core/`, `part_b_gauss/`, `part_a_sa/`, `books/` and `data_v1/`: unchanged.

## 2026-11-27 (later) — SA and Gaussian runs written to `results/`; other pairs' notes fixed

Pairs A and B agreed that Pair C may write their methods' results for the two checks above and fix
the notes listed under "Noted for other pairs". Same environment as the entry above.

**Commands.**

```bash
python part_c_t/run_experiments.py --manifest <the two bbbfund rows> --models SA GAUSS
python part_c_t/paired_intervals.py --models GAUSS --labels conc_len_20pct_bbbfund conc_bby_20pct_bbbfund
python part_c_t/random_books.py --models SA GAUSS
python part_c_t/compare_models.py
```

Every number reproduces the check-folder numbers in the entry above exactly (SA 77.048 and 75.767;
Gaussian VaR 122.015 and 94.472, ES 146.061 and 117.529; Gaussian paired VaR intervals [48.926,
52.027] and [19.600, 24.258]; the random-book summary table unchanged). The existing rows of every
table are unchanged. `hedge_effectiveness.png` was redrawn here, so every figure `compare_models.py`
writes now uses one font (Inter); Pair B's own diagnostic figures (`convergence_GAUSS_base.png`,
`top_issuers_GAUSS_base.png`) keep their plain matplotlib style and were not redrawn, since that
would mean rerunning `run_gauss.py` and replacing its platform-specific bootstrap intervals.

**Files fixed for other pairs (text only; no code path or number changes).**

- `part_a_sa/README.md`: hedge-table item ticked, with where the runs are and that the B2 rerun is
  tracked in `part_c_t/README.md`; example commands now use `books/conc_len_20pct.csv` /
  `conc_len_20pct` and `books/fallen_angel_universe.csv`.
- `part_a_sa/run_sa.py`: docstring example label `conc_len_20pct`.
- `books/README.md`: cites standard v2.0 (part 2 stress books, part 3 hedges); `build_hedges.py`
  added to the commands; pointer to the rating-neutral books in `part_c_t/extra_books/`.
- `books/build_books.py`, `tests/test_books.py`: docstrings cite v2.0, part 2.
- `data_v1/README.md`: example label `conc_len_20pct`; the `isin` bug recorded as a known issue
  (line 71 of `build_portfolio.py`; left unfixed before the freeze, as decided). No data file changed.

**Still open, deliberately not changed.** `run_gauss.py` has no `--universe` / `--label`: every
book goes through `run_experiments.py`, so it is not needed. Standard section 1.4 still describes
book runs one runner at a time; the signed-off standard is left as it is.
