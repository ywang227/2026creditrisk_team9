# Part A — Standardised approach (SA)

This directory holds Part A's work: a script that produces K_SA in one run, and a notebook if you
want one. Name things to match Part B, so `run_sa.py`.

## What to take from core

`core` is the shared interface for all three models. Do not read the CSVs again or write your own
validation:

```python
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import load_inputs, validate_inputs, position_losses

universe, positions = load_inputs(ROOT / "data_v1")
```

- `load_inputs(data_dir)` reads `universe.csv` and `portfolio.csv`, runs the full input validation
  and returns the two frames.
- `validate_inputs(universe, positions)` validates a positions frame you built yourself, for a
  concentration or hedge scenario.
- Everything SA needs is in those two frames: `rw_sa`, `lgd_sa`, `notional_usd`,
  `notional_signed_usd`, `pnl_usd`, `rating_final`, `block`, plus the index constituents in
  `data_v1/cdx_members.csv` for the look-through split.

The simulation and VaR/ES machinery in `core` (`simulate_defaults`, `var_es`,
`bootstrap_intervals`) is for the copulas. SA does not need it.

## Sign convention — do not redefine it

`direction` is the **default-risk** direction, not the buy/sell direction: `LONG` loses on default
(holding a bond, selling protection), `SHORT` gains on default (buying protection).
`notional_usd` is always positive; `notional_signed_usd` carries the sign.

SA's JTD follows `data_v1/README.md`:

```text
JTD_long  = max(lgd_sa * N + pnl, 0)
JTD_short = min(lgd_sa * N + pnl, 0)
```

with N taken from `notional_usd`.

## Output convention

Write to `results/` in the repository root, as `results_SA_<scenario>.csv` for the one-row summary
and `results_SA_<scenario>_issuers.csv` for the per-issuer table. All three models share that
directory, because the final report compares SA, GAUSS and T side by side. For the summary columns,
look at `results/results_GAUSS_base.csv`: for SA, `capital_usd` is K_SA, and `es_usd`, `ci_*`,
`n_sims` and `seed` stay empty.

## Data discipline

`data_v1/` is a published read-only snapshot, valuation date 2026-10-14. **Do not edit its CSVs
locally.** If you find a data problem, tell the data owner, who changes the scripts in
`data_v1/scripts/`, re-runs them and publishes a v2.
