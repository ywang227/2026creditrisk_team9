# Part A — Standardised approach (SA)

Basel MAR22 standardised default risk charge on the same book as Parts B and C.

**Base book: K_SA = 76.540 USD mm, HBR = 0.992.** Gaussian VaR is 0.93 × K_SA and Student-t VaR
1.51 × K_SA, inside the plan's expected 0.8–2 × range.

## Files

| File | Role |
| --- | --- |
| `core/sa.py` | The engine (exported from `core`): JTD, maturity scaling, obligor netting, HBR, risk weights, attribution, CDX look-through split |
| `part_a_sa/run_sa.py` | Runner: writes `results/results_SA_<scenario>.csv`, `_issuers.csv`, `_blocks.csv` |
| `part_a_sa/sa_hand_example.xlsx` | The three-name example worked by hand with live formulas |
| `tests/test_sa.py` | Pins the engine to the hand example, the MAR22 rules and the base number |

The engine lives in `core`, like the copula engine, so C2's experiment runner and the hedge books
can call it the same way. Import from `core`, never from `core.sa`.

## Running it

```bash
$PY part_a_sa/run_sa.py                     # base book
$PY part_a_sa/run_sa.py --scenario all      # base + lgd75, load_up25, load_down25, load_2020
$PY part_a_sa/run_sa.py --positions books/conc.csv --label conc_single_20pct
$PY part_a_sa/run_sa.py --universe books/fallen.csv --label fallen_angel
$PY -m unittest tests.test_sa               # 10 tests, < 1 s
$PY part_c_t/compare_models.py              # SA joins every comparison table and figure
```

The charge is deterministic, so there is no seed, no simulation and no interval. `lgd75` and the
three loading scenarios change copula assumptions only; SA is unchanged by construction, and those
files exist so the change-in-capital table and the tornado chart show SA at zero
(`sa_unchanged_by_construction = True`). A scenario book needs `--label`, so it cannot overwrite
`results_SA_base.csv`.

## Method (MAR22)

All issuers are corporates, so the book is one bucket (MAR22.22) and the total charge is that
bucket's charge.

```text
JTD_long   = max(lgd_sa * N + pnl, 0)                  N = notional_signed_usd (> 0 long, < 0 short)
JTD_short  = min(lgd_sa * N + pnl, 0)                  MAR22.13-22.14
scaled JTD = JTD * min(max(years to maturity, 0.25), 1)   MAR22.16-22.17
net JTD_i  = sum of scaled JTDs of obligor i           MAR22.18-22.20
HBR        = sum net long / (sum net long + sum |net short|)          MAR22.23
K_SA       = max(sum RW_i * net long_i - HBR * sum RW_i * |net short_i|, 0)   MAR22.24
```

- **N is the signed notional.** With the always-positive `notional_usd` a bought CDS would get
  `min(0.75 * N + pnl, 0) = 0` and every hedge would vanish. `tests/test_sa.py` checks this.
- LGD: senior 75%, subordinated 100% (MAR22.12). Every v1 position is senior; the HY index has two
  subordinated constituents (Boyd Gaming, TransDigm), which matters for the index hedge.
- Netting: a short offsets a long only if it is of the same or lower seniority (MAR22.19); the
  engine refuses a senior short against only a subordinated long rather than netting it silently.
- Maturity: every v1 position has more than one year left, so all weights are 1. The scaling is
  still implemented and tested, because hedges or scenario books may have shorter maturities.
- Risk weights come from `universe.rw_sa` (worst-of S&P / Moody's rating, MAR22.24 Table 2).
- Attribution: a net-long issuer contributes `RW * net JTD`, a net-short issuer
  `HBR * RW * net JTD` (negative). Issuer, block and position contributions add up exactly to the
  charge before its zero floor. A position's share is proportional to its scaled JTD.
- Index hedges: `decompose_index()` splits a CDX trade into one CDS row per constituent
  (weight × notional, index MTM pro rata, seniority from `cdx_members.csv`), MAR22.21. The same
  rows go to the copula engine, which also needs single names.

## Hand-worked example (USD mm)

| Position | Issuer | Rating / RW | Signed N | P&L | JTD | Maturity weight | Scaled JTD |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Long bond | X | BBB / 6% | 10 | −0.5 | 7.000 | 1 | 7.000 |
| Bought CDS | X | BBB / 6% | −4 | +0.1 | −2.900 | 1 | −2.900 |
| Sold CDS, 6 months | Y | BB / 15% | 5 | +0.2 | 3.950 | 0.5 | 1.975 |
| Bought CDS, 2 months | Z | A / 3% | −8 | −0.1 | −6.100 | 0.25 (floor) | −1.525 |

Net JTD: X 4.100, Y 1.975, Z −1.525. HBR = 6.075 / 7.600 = 0.799342.
K_SA = 0.06 × 4.1 + 0.15 × 1.975 − 0.799342 × 0.03 × 1.525 = 0.54225 − 0.03657 = **0.5056801**.
The spreadsheet and `tests/test_sa.py::HandExampleTests` give the same number.

## Base-book results

| Block | Notional | SA contribution | Gaussian ES contribution | Student-t ES contribution |
| --- | ---: | ---: | ---: | ---: |
| IG bond book | 600 | 20.234 | 27.119 | 60.847 |
| HY bond book | 400 | 55.765 | 57.678 | 90.783 |
| Financials CDS block | 100 | 3.829 | 12.797 | 18.005 |
| CDS-bond basis | 50 | −3.288 | −2.763 | −6.325 |
| **Total** | 1,150 | **76.540** (K_SA) | 94.830 (ES) | 163.310 (ES) |

(USD mm; copula block contributions add up to ES, not VaR.)

What the numbers show:

- **HY drives SA**: 40% of notional, 73% of K_SA, because BB/B risk weights (15%/30%) are 2.5–5
  times BBB's 6%.
- **The financials block is where SA is lightest relative to the copulas**: 3.8 under SA against
  12.8 Gaussian ES. SA puts banks and insurers in the corporate bucket with no sector add-on; the
  copula's financials factor makes their defaults cluster.
- **The equal-notional basis packages are net short under SA.** The bonds trade below par
  (e.g. WMT at 85.7), so the long JTD is 0.75 × 10 − 1.43 = 6.07 while the bought CDS is
  −7.85; the five issuers net to −5.9 mm short. HBR = 0.992 means those shorts offset almost
  fully. Sizing the hedge to the bond's JTD rather than its notional would make them flat.
- By rating notch, copula/SA is widest at A- (3.5 ×) and BBB- (2.2 ×) and below 1 at BB+ (0.7 ×),
  matching the plan's expectation that one risk weight covering several PDs is where the methods
  disagree most (`results/comparison_by_rating.csv`).

## Still to do (Pair A, weeks 3–4)

- [ ] Fallen angels: choose the BBB names to downgrade, update `rating_final`, `rw_sa`, `pd_1y`
      in a scenario universe, run all three engines.
- [ ] Concentration: one name from 1% to 20% of notional (the plan says 2%; the v1 book is equal
      weight, 100 bond names at 1% each), one sector doubled, total notional fixed. Pick the name
      with a two-way CDS quote and a PD near 0.1%.
- [ ] Hedges (a), (b), (c): top five by Gaussian `incremental_var_usd`; same-sector proxies; CDX IG /
      HY via `decompose_index`. Equal notional, then equal cost from two-way quotes; CDX HY price to
      spread.
- [ ] Overlap of the copula and SA top-five lists.

## Data discipline

`data_v1/` is a published read-only snapshot, valuation date 2026-10-14. **Do not edit its CSVs
locally.** If you find a data problem, tell the data owner, who changes the scripts in
`data_v1/scripts/`, re-runs them and publishes a v2.
