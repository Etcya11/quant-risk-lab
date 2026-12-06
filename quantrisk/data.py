"""
Price loading with an on-disk cache, plus a synthetic market for offline runs.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

CACHE_DIR = Path(".cache")


def load_prices(tickers, start="2018-01-01", end=None, cache=True) -> pd.DataFrame:
    """Adjusted close prices for one or more tickers from Yahoo Finance.

    Results are cached as CSV keyed by tickers and dates, so re-runs and the
    dashboard do not hit the network again.
    """
    tickers = [tickers] if isinstance(tickers, str) else list(tickers)
    key = "_".join(t.replace("^", "").replace(".", "-") for t in tickers)
    path = CACHE_DIR / f"{key}_{start}_{end or 'latest'}.csv"
    if cache and path.exists():
        return pd.read_csv(path, index_col=0, parse_dates=True)

    import yfinance as yf
    data = yf.download(tickers, start=start, end=end, auto_adjust=True,
                       progress=False, actions=False)
    if data is None or data.empty:
        raise RuntimeError("No price data returned. Check tickers, dates or network.")
    close = data["Close"]
    if isinstance(close, pd.Series):
        close = close.to_frame(tickers[0])
    close = close[[t for t in tickers if t in close.columns]]
    close = close.dropna(how="all").ffill().dropna()
    if len(close) < 300:
        raise RuntimeError("Fewer than 300 observations. Use a longer date range.")
    if cache:
        CACHE_DIR.mkdir(exist_ok=True)
        close.to_csv(path)
    return close


def log_returns(prices) -> pd.DataFrame | pd.Series:
    return np.log(prices / prices.shift(1)).dropna()


def synthetic_prices(tickers, start="2015-01-01", end="2026-11-30", seed=7,
                     crash=("2020-02-20", "2020-04-15"),
                     rate_shock=("2022-01-03", "2022-06-30")) -> pd.DataFrame:
    """A realistic fake market for testing without network access.

    Each asset follows a GJR-GARCH(1,1) with Student-t shocks. Assets share a
    common market factor (correlation about 0.4 to 0.6). Volatility is
    multiplied during a crash window and a milder rate-shock window, so the
    backtest and stress tests have real stress periods to work with. The
    first ticker is treated as the index and has the highest factor loading.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    n, k = len(dates), len(tickers)
    nu = 5.0
    tscale = np.sqrt((nu - 2) / nu)

    loadings = np.full(k, 0.7)
    loadings[0] = 0.95
    loadings[1:] = rng.uniform(0.55, 0.8, k - 1)
    idio = np.sqrt(1 - loadings ** 2)

    omega = rng.uniform(3e-6, 6e-6, k)
    alpha = rng.uniform(0.02, 0.05, k)
    gamma = rng.uniform(0.06, 0.12, k)
    beta = rng.uniform(0.86, 0.90, k)
    drift = rng.uniform(0.0002, 0.0006, k)

    stress = np.ones(n)
    for (a, b), mult in [(crash, 3.2), (rate_shock, 1.6)]:
        stress[(dates >= a) & (dates <= b)] = mult

    h = omega / (1 - alpha - gamma / 2 - beta)
    eps_prev = np.zeros(k)
    r = np.empty((n, k))
    for t in range(n):
        if t:
            h = omega + (alpha + gamma * (eps_prev < 0)) * eps_prev ** 2 + beta * h
        f = rng.standard_t(nu) * tscale
        e = rng.standard_t(nu, k) * tscale
        z = loadings * f + idio * e
        eps = np.sqrt(h) * z * stress[t]
        if crash and dates[t] >= pd.Timestamp(crash[0]) and dates[t] <= pd.Timestamp(crash[0]) + pd.Timedelta(days=25):
            eps -= 0.011 * loadings  # downward drift during the crash leg
        r[t] = drift + eps
        eps_prev = eps / stress[t]
    start_px = rng.uniform(500, 3000, k)
    start_px[0] = 10_000
    prices = start_px * np.exp(np.cumsum(r, axis=0))
    return pd.DataFrame(prices, index=dates, columns=list(tickers))
