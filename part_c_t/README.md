# Part C — Student-t copula

## The one thing to read first: the engine is not in this directory

**Do not write a second t copula engine here.** `core/copula.py` is already the shared engine for
both Gaussian and Student-t. The T work is **two branches inside two functions**, both of which
currently raise `NotImplementedError`, with `tests/test_copula.py::SimulationTests` pinning that
behaviour — change that test when you implement it.

What belongs here is `run_t.py` (run the scenarios, print the capital, modelled on
`part_b_gauss/run_gauss.py`) and your own notebook.

## The two branches to fill in

### 1. `default_thresholds()` in `core/copula.py`

Take thresholds from the t quantile, leaving the target PDs unchanged:

```python
if model == "T":
    from scipy.stats import t
    return t.ppf(pd_1y, df=nu)
```

### 2. `draw_latent_variables()` in `core/copula.py`

Build **exactly the same** correlated latents as the Gaussian case, then apply one chi-square
scale per scenario:

```python
latent = market * a + sector * b + residual * residual_loading   # same as GAUSS
if model == "T":
    scale = np.sqrt(scale_rng.chisquare(nu, size=(size, 1)) / nu)
    latent = latent / scale        # note size=(size, 1): one scale shared by the whole row
```

**Every issuer in a scenario (one row) must share that single scale.** Drawing it per issuer
destroys the tail dependence and leaves you with t margins instead of a t copula. `scale_rng` is
already split off via `SeedSequence(seed).spawn(2)` and threaded through for exactly this purpose,
so use it.

Everything downstream — losses, VaR/ES, the bootstrap, issuer and block attribution, CSV output —
is reused unchanged.

## Degrees of freedom ν

`data_v1/nu_estimate.csv` is in **key-value** form, not a one-row parameter table:

```python
import pandas as pd
nu_values = pd.read_csv(ROOT / "data_v1/nu_estimate.csv", index_col=0).iloc[:, 0]
nu = float(nu_values.loc["nu_hat"])   # about 9.552036, 95% interval [9.098, 10.053]
```

## What to take from core

```python
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import load_inputs, run_model, save_results

universe, positions = load_inputs(ROOT / "data_v1")
result = run_model(universe, positions, model="T", nu=nu, scenario="base",
                   n_sims=1_000_000, seed=772, recovery=0.40)
save_results(result, ROOT / "results")
```

`result` is a plain dictionary: `summary` (dict), `issuers` and `blocks` (DataFrames), and `losses`
(the portfolio loss of every scenario).

## Validation to add once it works

1. **PDs unchanged.** Simulated default frequencies still match `pd_1y` in `universe.csv` — follow
   `part_b_gauss/validate_gauss.py::check_default_probabilities`.
2. **Large ν converges to Gaussian.** At ν = 1000, VaR and ES should approach the GAUSS baseline
   (71.368 / 94.830 USD millions).
3. **Tail dependence.** At the estimated ν, joint defaults are more frequent than under Gaussian
   and the ES/VaR ratio is larger.
4. **ν sweep.** Run at least ν = 4, 9.55 and 30, side by side with Gaussian.

## Output convention

Write to `results/` in the repository root as `results_T_<scenario>.csv`, with scenario names
following the data spec (`base`, `nu_4`, and so on). `save_results()` builds the filename from
`model` and `scenario`, so there is no need to assemble it yourself.

## Data discipline

`data_v1/` is a published read-only snapshot. Do not edit its CSVs.
