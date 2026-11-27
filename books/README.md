# Stress and hedge books

Pair A's derived books, built from the read-only `data_v1/` by `books/build_books.py` and run
through all three engines by `part_c_t/run_experiments.py`. Each book changes exactly one input
from `base` (Stress Test and Hedging Standard v2.0, part 2 for the stress books, part 3 for the
hedges).

```bash
python books/build_books.py                                              # rebuild the stress books
python books/build_hedges.py                                             # rebuild the hedge books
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

The professor's rating-neutral versions of the two 20% books (`conc_len_20pct_bbbfund`,
`conc_bby_20pct_bbbfund`: the 20% name funded only by the other RW-6% bonds, so the rating mix does
not change) are built by `part_c_t/build_rating_neutral_books.py` into `part_c_t/extra_books/`,
reusing `scale_bonds()` and `check_positions()` from `build_books.py`.

## Week 4 hedges

Built by `books/build_hedges.py` (standard v2.0, part 3). Each package comes in two files:
`<ID>.csv` is the hedged book the standard asks for (the 115 base rows P001–P115 unchanged, then
the hedge rows), and `<ID>_rows.csv` holds the hedge rows alone, which is what
`run_experiments.py --add-positions` reads. The manifest points at the `_rows` files.

| ID | Protection bought | Notional | Annual cost | Quotes |
| --- | --- | ---: | ---: | --- |
| `hedge_a` | RIG, SVC, MGM, ALLY (USD 20mm), CZR: the Gaussian top five by incremental VaR (H1, H4) | 60.0 | 0.807 | 1 of 5 two-way |
| `hedge_a_sa` | RIG, NBR, NCLH, CLF, NWL: the SA top five by contribution (H2) | 50.0 | 1.076 | 1 of 5 two-way |
| `hedge_b` | VENLNG, HOUS, CVNA, HST (USD 20mm), KSS: one same-sector proxy per (a) target | 60.0 | 1.046 | 2 of 5 two-way |
| `hedge_c` | CDX IG 40.4 + CDX HY 19.6, split into 225 constituent rows (H3) | 60.0 | 0.917 | both indices two-way |
| `hedge_b_eqcost` | (b) × 0.771, to the annual cost of (a) | 46.3 | 0.807 | indicative |
| `hedge_c_eqcost` | (c) × 0.880, to the annual cost of (a) | 52.8 | 0.807 | indicative |

(USD mm; costs are USD mm a year.)

- Single-name rows: `position_id` H001–H005, block `Hedge`, 5Y bought protection maturing
  2031-12-20, senior, `lgd_sa` 0.75; issuer fields from `universe.csv`; spread, coupon and quote
  type from `data_v1/inputs/cds.csv`; bond columns blank; `basis_package` False.
- Index rows: `decompose_index()` with IDs IDXIG001–IDXIG125 and IDXHY001–IDXHY100, block
  `Index hedge`; Boyd Gaming and TransDigm are subordinated (LGD 100% under SA).
- Marks (H5): `(s − c)/10,000 × RPV01(s) × N`, with `rpv01()` copied from
  `data_v1/scripts/build_portfolio.py`; the script asserts it reproduces every base-book CDS mark.
  CDX IG −0.708, CDX HY (100 − 106.149)/100 × 19.6 = −1.205.
- `hedge_costs.csv`: one row per package and name; CDX HY's price converts to a 343.4 bp spread.
- `top_five_overlap.csv`: Gaussian, SA and Student-t top five side by side, with the proxy of
  each Gaussian target.
