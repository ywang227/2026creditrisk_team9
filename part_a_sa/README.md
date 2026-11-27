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
$PY part_a_sa/run_sa.py --positions books/conc_len_20pct.csv --label conc_len_20pct
$PY part_a_sa/run_sa.py --universe books/fallen_angel_universe.csv --label fallen_angel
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

## Week 3 stress books (SA)

The eight books are in `books/` (see `books/README.md`), registered in
`part_c_t/experiments_manifest.csv` and run with `run_experiments.py`. SA is deterministic, so
these are the final SA numbers; the copula columns come from the full 1M run on B2's machine.

| ID | K_SA | Change | Change % |
| --- | ---: | ---: | ---: |
| `fallen_angel` | 84.428 | +7.888 | +10.3% |
| `conc_len_05pct` | 75.244 | −1.295 | −1.7% |
| `conc_len_10pct` | 73.626 | −2.914 | −3.8% |
| `conc_len_20pct` | 70.390 | −6.149 | −8.0% |
| `conc_bby_05pct` | 74.979 | −1.561 | −2.0% |
| `conc_bby_10pct` | 73.029 | −3.511 | −4.6% |
| `conc_bby_20pct` | 69.130 | −7.410 | −9.7% |
| `conc_sector_x2` | 84.880 | +8.340 | +10.9% |

(USD mm, against base 76.540.)

- **Fallen angels**: the ten names' net JTD (87.6) times the 9-point jump in risk weight
  (6% → 15%) is the whole move. The PD behind it rises only from 0.20% to 0.26%: the cliff at the
  investment-grade line is a rule, not a change in default risk.
- **Single-name concentration lowers K_SA.** This goes the other way from the standard's QA
  direction check (section 9, item 6), so it carries this explanation. The standardised approach
  has no concentration term: capital is a weighted sum of JTD. A dollar of the LEN bond costs
  6% × 0.73 (its JTD per dollar) = 4.4 cents of capital; the average bond-book dollar costs
  7.6 cents (76.0 of K_SA on 1,000 of bonds), because 40% of the bonds are BB/B at 15–30%.
  Moving notional into LEN or BBY therefore lowers the sum, almost linearly in the share moved. A copula, by contrast, sees one large
  exposure whose default alone can sit in the 99.9% tail. `tests/test_books.py` pins both
  properties.
- **Sector doubling raises K_SA** only because Consumer Discretionary is HY-heavy (13 of its 21
  bonds), not because of the concentration itself.

## Week 4 hedges (SA)

Built by `books/build_hedges.py` (see `books/README.md`), run with `run_experiments.py`.

| ID | K_SA | Saved | Effectiveness | Saved per USD 1mm | Saved per USD of cost |
| --- | ---: | ---: | ---: | ---: | ---: |
| `hedge_a` | 65.112 | 11.428 | 14.9% | 0.190 | 14.2 |
| `hedge_a_sa` | 65.006 | 11.534 | 15.1% | 0.231 | 10.7 |
| `hedge_b` | 66.467 | 10.073 | 13.2% | 0.168 | 9.6 |
| `hedge_c` | 71.053 | 5.487 | 7.2% | 0.091 | 6.0 |
| `hedge_b_eqcost` | 68.659 | 7.881 | 10.3% | 0.170 | 9.8 |
| `hedge_c_eqcost` | 71.699 | 4.841 | 6.3% | 0.092 | 6.0 |

(USD mm; cost-based columns are indicative.)

- **Under SA a proxy hedge is almost as good as a matching one.** With HBR at 0.99, a short on a
  name the book does not hold is recognised almost in full, at that name's own risk weight. The
  five proxies are rated like their targets, so (b) saves 10.1 against 11.4 for (a). A copula
  credits a proxy only through its correlation with the target.
- **The index hedge saves least per dollar** under SA: most of its notional sits on IG
  constituents at 0.5–6% weights.
- **SA prefers its own list per dollar of protection** (0.231 against 0.190), because it puts all
  USD 50mm on 30%-weight B names; (a) spends USD 20mm on ALLY at 6%.

## Still to do (Pair A, week 4)

- [x] Fallen angels, concentration and sector books (week 3).
- [x] Hedge books (a), (a-SA), (b), (c), equal-cost (b) and (c), `hedge_costs.csv`,
      `top_five_overlap.csv`, SA charge on each hedge.
- [x] Copula columns of the hedge table: 1M-scenario Student-t (Pair C, 24 Nov) and Gaussian
      (Pair B, 26 Nov) runs are in `results/hedge_comparison.csv`. The official rerun on B2's
      machine is tracked under Open items in `part_c_t/README.md`.

## Data discipline

`data_v1/` is a published read-only snapshot, valuation date 2026-10-14. **Do not edit its CSVs
locally.** If you find a data problem, tell the data owner, who changes the scripts in
`data_v1/scripts/`, re-runs them and publishes a v2.
