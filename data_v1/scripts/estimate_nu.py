"""Estimate the Student-t copula degrees of freedom nu from weekly equity returns.

Method (profile likelihood, as in Demarta & McNeil 2005):
  1. Take every issuer whose loadings were estimated (data/universe.csv) and that has a
     full return history, so all series share one window.
  2. Pseudo-observations u = rank / (n + 1) per series (no marginal model needed).
  3. Fix the correlation matrix to the one implied by the two-factor model,
     R = A A' + diag(1 - a^2 - b^2), so nu is the only free parameter.
  4. Maximise the t-copula log-likelihood over nu.
Run after build_universe.py:  python estimate_nu.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, special, stats

DATA = Path(__file__).parent / "data"
U = pd.read_csv(DATA / "universe.csv")
eq = pd.read_csv(DATA / "equity_weekly.csv", parse_dates=["date"]).set_index("date")
ret = np.log(eq).diff().iloc[1:]

use = U[(U.loading_source == "estimated")].drop_duplicates("equity_series")
use = use[use.equity_series.map(lambda t: ret[t].notna().all())]
R_ret = ret[use.equity_series.tolist()]
n, d = R_ret.shape
u = (R_ret.rank() / (n + 1)).to_numpy()

sectors = sorted(use.sector.unique())
A = np.zeros((d, 1 + len(sectors)))
A[:, 0] = use.a.to_numpy()
for j, s in enumerate(sectors):
    A[(use.sector == s).to_numpy(), 1 + j] = use.b.to_numpy()[(use.sector == s).to_numpy()]
R = A @ A.T + np.diag(1 - use.sys_var.to_numpy())
L = np.linalg.cholesky(R)
logdetR = 2 * np.log(np.diag(L)).sum()


def loglik(nu):
    x = stats.t.ppf(u, nu)
    z = np.linalg.solve(L, x.T)                  # d x n
    q = (z ** 2).sum(axis=0)
    joint = (special.gammaln((nu + d) / 2) - special.gammaln(nu / 2)
             - d / 2 * np.log(nu * np.pi) - 0.5 * logdetR
             - (nu + d) / 2 * np.log1p(q / nu))
    marg = stats.t.logpdf(x, nu).sum(axis=1)
    return (joint - marg).sum()


grid = np.array([2.5, 3, 4, 5, 6, 8, 10, 12, 15, 20, 30, 50, 100])
ll = np.array([loglik(v) for v in grid])
res = optimize.minimize_scalar(lambda v: -loglik(v), bounds=(2.1, 200), method="bounded")
nu_hat = res.x
# profile-likelihood 95% interval: loglik within 1.92 of the max
f = lambda v: loglik(v) - (-res.fun - 1.92)
lo = optimize.brentq(f, 2.1, nu_hat)
hi = optimize.brentq(f, nu_hat, 500) if f(500) < 0 else np.inf

print(f"names: {d}, weeks: {n}, window {R_ret.index[0].date()} to {R_ret.index[-1].date()}")
print(pd.DataFrame({"nu": grid, "loglik": ll.round(1)}).to_string(index=False))
print(f"nu_hat = {nu_hat:.2f}   95% profile CI [{lo:.2f}, {hi:.2f}]")
print(f"loglik gain over Gaussian (nu=1e4): {(-res.fun - loglik(1e4)):.1f}")

# lower tail dependence for a typical pair (Demarta & McNeil 2005, eq. for t copula)
for rho in (0.25, 0.43):
    lam = 2 * stats.t.cdf(-np.sqrt((nu_hat + 1) * (1 - rho) / (1 + rho)), nu_hat + 1)
    print(f"lambda_L at rho={rho}: {lam:.3f}")
pd.Series({"nu_hat": nu_hat, "ci_lo": lo, "ci_hi": hi, "names": d, "weeks": n}).to_csv(DATA / "nu_estimate.csv")
