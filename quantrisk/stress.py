"""
Stress testing: historical replays, worst observed windows, hypothetical
price shocks, and volatility / correlation stress of the parametric VaR.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def historical_replay(prices: pd.DataFrame, weights: dict, scenarios: dict) -> pd.DataFrame:
    """Apply today's weights to each named historical window (buy and hold)."""
    w = pd.Series(weights, dtype=float)
    w = w / w.sum()
    rows = {}
    for name, (a, b) in scenarios.items():
        px = prices.loc[a:b, w.index]
        if len(px) < 2:
            continue
        rel = px / px.iloc[0]
        value = rel @ w
        dd = (value / value.cummax() - 1).min()
        daily = value.pct_change().dropna()
        rows[name] = {
            "start": px.index[0].date(), "end": px.index[-1].date(),
            "days": len(px) - 1,
            "portfolio_return": value.iloc[-1] - 1,
            "max_drawdown": dd,
            "worst_day": daily.min(),
            "worst_asset": (rel.iloc[-1] - 1).idxmin(),
            "worst_asset_return": (rel.iloc[-1] - 1).min(),
        }
    return pd.DataFrame(rows).T


def worst_windows(port_log_returns: pd.Series, windows=(1, 5, 10, 21)) -> pd.DataFrame:
    rows = {}
    for d in windows:
        roll = port_log_returns.rolling(d).sum()
        end = roll.idxmin()
        rows[f"{d}-day"] = {"loss": -(np.exp(roll.min()) - 1), "window_end": end.date()}
    return pd.DataFrame(rows).T


def hypothetical_shocks(weights: dict, shocks: dict) -> pd.DataFrame:
    """shocks = {name: {ticker or '*': simple return}}; '*' applies to all."""
    w = pd.Series(weights, dtype=float)
    w = w / w.sum()
    rows = {}
    for name, spec in shocks.items():
        r = pd.Series(spec.get("*", 0.0), index=w.index, dtype=float)
        for t, v in spec.items():
            if t != "*" and t in r.index:
                r[t] = v
        rows[name] = {"portfolio_return": float(r @ w),
                      "loss_contribution_top": (-(r * w)).idxmax()}
    return pd.DataFrame(rows).T


def stressed_cov(cov: np.ndarray, vol_mult=1.0, corr_shift=0.0) -> np.ndarray:
    """Scale vols by vol_mult and push correlations toward 1 by corr_shift."""
    s = np.sqrt(np.diag(cov))
    R = cov / np.outer(s, s)
    R = R + corr_shift * (1 - R)
    np.fill_diagonal(R, 1.0)
    s2 = s * vol_mult
    return R * np.outer(s2, s2)


def vol_corr_grid(port_model, level=0.99, vol_mults=(1.0, 1.5, 2.0, 3.0),
                  corr_shifts=(0.0, 0.25, 0.5, 0.75)) -> pd.DataFrame:
    base = port_model.cov_next
    grid = {}
    for c in corr_shifts:
        grid[f"corr +{c:.0%} to 1"] = {
            f"vol x{v:g}": port_model.parametric_var(level, stressed_cov(base, v, c))[0]["VaR"]
            for v in vol_mults
        }
    return pd.DataFrame(grid).T
