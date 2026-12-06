"""
Multi-day Monte Carlo scenario analysis (the upgraded version of the original
three-model script). Every model is fitted on the same history and simulated
from the same starting price.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def paths_from_returns(s0, sim_returns):
    """(horizon, n) log returns -> (horizon + 1, n) price paths."""
    n = sim_returns.shape[1]
    return s0 * np.exp(np.vstack([np.zeros(n), np.cumsum(sim_returns, axis=0)]))


def path_metrics(paths, level=0.95, loss_threshold=0.10) -> dict:
    s0 = paths[0, 0]
    terminal = paths[-1]
    ret = terminal / s0 - 1.0
    losses = -ret
    var = np.quantile(losses, level)
    es = losses[losses >= var].mean()
    peak = np.maximum.accumulate(paths, axis=0)
    mdd = (paths / peak - 1.0).min(axis=0)
    return {
        "Mean terminal price": terminal.mean(),
        "Median terminal price": np.median(terminal),
        "5th pct price": np.quantile(terminal, 0.05),
        "95th pct price": np.quantile(terminal, 0.95),
        "P(loss)": np.mean(ret < 0),
        f"VaR {level:.0%}": var,
        f"ES {level:.0%}": es,
        f"P(loss > {loss_threshold:.0%})": np.mean(losses > loss_threshold),
        "Mean max drawdown": mdd.mean(),
        "95th pct max drawdown": np.quantile(mdd, 0.05),
    }


def run_scenarios(prices: pd.Series, models: dict, horizon=252, n_sims=10_000,
                  fit_window=None, level=0.95, loss_threshold=0.10, seed=42):
    """Fit every model on the history, simulate paths, return (paths, table)."""
    r = np.log(prices / prices.shift(1)).dropna().to_numpy()
    if fit_window:
        r = r[-fit_window:]
    s0 = float(prices.iloc[-1])
    all_paths, rows, params = {}, {}, {}
    for name, m in models.items():
        rng = np.random.default_rng(seed)  # same seed per model: fair comparison
        m.fit(r)
        sims = m.simulate(r, horizon, n_sims, rng)
        all_paths[name] = paths_from_returns(s0, sims)
        rows[name] = path_metrics(all_paths[name], level, loss_threshold)
        params[name] = m.describe()
    return all_paths, pd.DataFrame(rows).T, params
