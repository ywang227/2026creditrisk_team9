# Stress and hedge books

Pair A's derived books, built from the read-only `data_v1/` by `books/build_books.py` and run
through all three engines by `part_c_t/run_experiments.py`. Each book changes exactly one input
from `base` (Stress Test and Hedging Standard v1.2, sections 5–6).

```bash
python books/build_books.py                                              # rebuild every book
python part_c_t/run_experiments.py --manifest part_c_t/experiments_manifest.csv
python part_c_t/compare_models.py
```

## Week 3 stress books

| ID | File | What changed | Issuers touched | Total notional before → after |
| --- | --- | --- | --- | --- |
| `fallen_angel` | `fallen_angel_universe.csv` (225 rows) | `rating_final` BBB- → BB+, `rating_band` BB, `rating_class` HY, `rw_sa` 0.06 → 0.15, `pd_1y` 0.0020 → 0.0026 (S1). Positions unchanged | AES, ALLY, ARW, BA, BAX, CPB, FCX, ORCL, OVV, RDN: 12 positions, USD 120mm long (10 bonds + sold protection on ALLY and RDN) | 1,150 → 1,150 |
| `conc_len_05pct` | `conc_len_05pct.csv` | LEN bond USD 10mm → 50mm; other 99 bonds × 0.9596 (USD 9.60mm) | LEN (BBB, PD 0.13%) + all bonds | 1,150 → 1,150 |
| `conc_len_10pct` | `conc_len_10pct.csv` | LEN bond → USD 100mm; others × 0.9091 (USD 9.09mm) | same | 1,150 → 1,150 |
| `conc_len_20pct` | `conc_len_20pct.csv` | LEN bond → USD 200mm; others × 0.8081 (USD 8.08mm) | same | 1,150 → 1,150 |
| `conc_bby_05pct` | `conc_bby_05pct.csv` | BBY bond USD 10mm → 50mm; others × 0.9596 | BBY (BBB+, PD 0.08%) + all bonds | 1,150 → 1,150 |
| `conc_bby_10pct` | `conc_bby_10pct.csv` | BBY bond → USD 100mm; others × 0.9091 | same | 1,150 → 1,150 |
| `conc_bby_20pct` | `conc_bby_20pct.csv` | BBY bond → USD 200mm; others × 0.8081 | same | 1,150 → 1,150 |
| `conc_sector_x2` | `conc_sector_x2.csv` | 21 Consumer Discretionary bonds × 2 (USD 210mm → 420mm); other 79 bonds × 0.7342 | 21 sector bonds + all bonds | 1,150 → 1,150 |

Rules applied to every positions book (`build_books.py` asserts each one):

- Shares are of bond notional B = USD 1,000mm, where every base bond is 1% (S2). For a target share
  w and a bond of notional n: the chosen bond × a = wB/n, every other bond × b = (1 − w)B/(B − n).
  Sector: sector bonds × 2, others × c = (B − 2S)/(B − S), S = USD 210mm, c = 0.734.
- `notional_usd`, `notional_signed_usd`, `mv_usd` and `pnl_usd` are scaled together, so bond
  prices do not change. CDS rows are identical to `data_v1/portfolio.csv`. The total stays
  USD 1,150mm.
- Every file passes `validate_inputs()`; the fallen-angel universe keeps all 225 rows and its
  `rw_sa` matches `rating_final`.

## Week 4 hedges

To build: `hedge_a.csv`, `hedge_b.csv`, `hedge_c.csv` (rows added to the base book, run with
`add_positions`), `hedge_costs.csv`, and `hedge_a_sa.csv` if D1 = B.
