"""Small diagnostics for the market plus sector factor model.

These functions return DataFrames so the runner can save them as CSV files.
They never change the published data_v1 inputs.
"""

import numpy as np
import pandas as pd


def implied_correlation(universe):
    """Correlation of latent returns, including independent issuer noise."""
    a = universe["a"].to_numpy(dtype=float)
    b = universe["b"].to_numpy(dtype=float)
    sectors = universe["sector"].to_numpy()
    same_sector = sectors[:, None] == sectors[None, :]
    correlation = np.outer(a, a) + np.outer(b, b) * same_sector
    np.fill_diagonal(correlation, 1.0)
    ids = universe["issuer_id"].to_numpy()
    return pd.DataFrame(correlation, index=ids, columns=ids)


def loading_summary(universe):
    """Summarize factor loadings and systematic variance by sector."""
    data = universe.assign(systematic_variance=universe["a"] ** 2 + universe["b"] ** 2)
    return data.groupby("sector", sort=True).agg(
        n_issuers=("issuer_id", "size"),
        mean_a=("a", "mean"),
        min_a=("a", "min"),
        max_a=("a", "max"),
        mean_b=("b", "mean"),
        min_b=("b", "min"),
        max_b=("b", "max"),
        mean_systematic_variance=("systematic_variance", "mean"),
        min_systematic_variance=("systematic_variance", "min"),
        max_systematic_variance=("systematic_variance", "max"),
    ).reset_index()


def _weekly_returns(equity_prices):
    """Accept a date column or a DatetimeIndex; keep genuine missing prices."""
    prices = equity_prices.copy()
    if "date" in prices.columns:
        prices = prices.set_index("date")
    prices.index = pd.to_datetime(prices.index)
    if prices.index.has_duplicates:
        raise ValueError("Equity prices contain duplicate dates.")
    prices = prices.sort_index().apply(pd.to_numeric, errors="raise")
    if (prices <= 0).any().any():
        raise ValueError("Observed equity prices must be positive.")
    return np.log(prices).diff()


def compare_equity_correlations(universe, equity_prices, min_weeks=52):
    """Compare model correlations with pairwise complete weekly log returns.

    Only explicit own/proxy tickers in universe.csv are used. Sector-average
    names and the documented non-USD BBD/B CN series have no comparable series.
    Different issuers sharing a proxy retain that ticker in the output.
    """
    returns = _weekly_returns(equity_prices)
    names = universe[
        universe["equity_kind"].isin(["own", "proxy"])
        & universe["equity_series"].isin(returns.columns)
        & universe["equity_series"].ne("BBD/B CN")
    ].reset_index(drop=True)
    model = implied_correlation(names).to_numpy()
    observed = returns[names["equity_series"].tolist()].copy()
    observed.columns = names["issuer_id"].tolist()
    empirical = observed.corr(min_periods=min_weeks).to_numpy()
    present = observed.notna().to_numpy(dtype=np.int64)
    counts = present.T @ present
    rows = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if not np.isfinite(empirical[i, j]):
                continue
            first, second = names.iloc[i], names.iloc[j]
            rows.append({
                "issuer_id_1": first["issuer_id"],
                "issuer_id_2": second["issuer_id"],
                "equity_series_1": first["equity_series"],
                "equity_series_2": second["equity_series"],
                "same_sector": first["sector"] == second["sector"],
                "n_weeks": int(counts[i, j]),
                "model_correlation": model[i, j],
                "equity_correlation": empirical[i, j],
                "difference": model[i, j] - empirical[i, j],
            })
    columns = ["issuer_id_1", "issuer_id_2", "equity_series_1", "equity_series_2",
               "same_sector", "n_weeks", "model_correlation", "equity_correlation", "difference"]
    return pd.DataFrame(rows, columns=columns)


def stress_2020_loadings(universe, equity_prices, min_weeks=26):
    """Re-fit the same factor regression using return dates in calendar 2020.

    Keep the original eligibility for directly estimated loadings. Require at
    least 26 weekly returns for a stress fit, floor negative a/b at zero and cap
    a squared plus b squared at .95. Other issuers use stress-peer medians.
    """
    returns = _weekly_returns(equity_prices)
    returns = returns.loc[returns.index.year == 2020]
    if "SPY" not in returns.columns or len(returns) < min_weeks:
        raise ValueError("SPY and sufficient 2020 weekly prices are required.")
    result = universe.copy()
    result["a_raw"] = np.nan
    result["b_raw"] = np.nan
    result["a"] = np.nan
    result["b"] = np.nan
    if "t_b" in result.columns:
        result["t_b"] = np.nan  # The full-sample t-statistic is not a 2020 fit.
    result["n_weeks_fit"] = 0
    result["fit_start"] = ""
    result["loading_source"] = "2020 sector peer fallback"
    directly_estimated = []

    for index, issuer in universe.iterrows():
        ticker, sector_etf = issuer["equity_series"], issuer["sector_etf"]
        eligible = issuer["loading_source"] == "estimated"
        if not eligible or ticker not in returns or sector_etf not in returns:
            continue
        data = returns[[ticker, "SPY", sector_etf]].dropna().to_numpy()
        if len(data) < min_weeks:
            continue
        y, market, sector = data.T
        if np.std(y, ddof=1) == 0 or np.std(market, ddof=1) == 0:
            continue
        market_fit = np.polyfit(market, sector, 1)
        sector_residual = sector - np.polyval(market_fit, market)
        design = np.column_stack([np.ones(len(data)), market, sector_residual])
        coefficients, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
        if rank < 3:
            continue
        a = coefficients[1] * np.std(market, ddof=1) / np.std(y, ddof=1)
        b = coefficients[2] * np.std(sector_residual, ddof=1) / np.std(y, ddof=1)
        result.loc[index, ["a_raw", "b_raw", "a", "b"]] = [a, b, max(a, 0), max(b, 0)]
        result.loc[index, "n_weeks_fit"] = len(data)
        result.loc[index, "fit_start"] = str(returns[[ticker, "SPY", sector_etf]].dropna().index[0].date())
        result.loc[index, "loading_source"] = "2020 estimated"
        directly_estimated.append(index)

    peers = result.loc[directly_estimated]
    for index in result.index.difference(directly_estimated):
        issuer = result.loc[index]
        same_sector = peers[peers["sector"] == issuer["sector"]]
        candidates = same_sector[same_sector["rating_class"] == issuer["rating_class"]]
        level = "sector+class"
        if len(candidates) < 3:
            candidates, level = same_sector, "sector"
        if candidates.empty:
            raise ValueError(f"No 2020 loading peers for {issuer['issuer_id']}.")
        result.loc[index, ["a", "b"]] = candidates[["a", "b"]].median().to_numpy()
        result.loc[index, "loading_source"] = f"2020 median of {len(candidates)} {level} peers"

    systematic = result["a"] ** 2 + result["b"] ** 2
    scale = np.sqrt(np.minimum(1.0, 0.95 / systematic.replace(0, np.nan))).fillna(1.0)
    result["a"] *= scale
    result["b"] *= scale
    result["sys_var"] = result["a"] ** 2 + result["b"] ** 2
    return result
