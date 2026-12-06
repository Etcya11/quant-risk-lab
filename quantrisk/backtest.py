"""
Rolling out-of-sample VaR / ES backtesting.

Each day t the models see only returns up to t-1. Parameters are re-estimated
every `refit_every` days on a rolling window; in between, the fitted
recursion is run forward so volatility still reacts daily.

Tests implemented
-----------------
Kupiec (1995) POF          : is the exception rate equal to 1 - level?
Christoffersen (1998) IND  : are exceptions independent (no clustering)?
Christoffersen CC          : joint test, LR_uc + LR_ind ~ chi2(2)
Basel traffic light        : binomial zones (green / yellow / red)
Acerbi-Szekely (2014) Z2   : ES backtest, 0 under H0, > 0 means ES too small
McNeil-Frey (2000)         : exceedance residuals L/ES - 1 have mean 0
Fissler-Ziegel FZ0 loss    : strictly consistent joint VaR/ES scoring rule,
                             lower is better; used to rank models
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import xlogy


# ----------------------------- coverage tests ------------------------------ #
def kupiec_pof(exceptions, level):
    x = int(np.sum(exceptions))
    T = len(exceptions)
    p = 1.0 - level
    phat = x / T
    ll0 = xlogy(T - x, 1 - p) + xlogy(x, p)
    ll1 = xlogy(T - x, 1 - phat) + xlogy(x, phat)
    lr = -2.0 * (ll0 - ll1)
    return float(lr), float(stats.chi2.sf(lr, 1))


def christoffersen(exceptions, level):
    """Returns (LR_ind, p_ind, LR_cc, p_cc)."""
    e = np.asarray(exceptions, dtype=int)
    prev, curr = e[:-1], e[1:]
    n00 = np.sum((prev == 0) & (curr == 0))
    n01 = np.sum((prev == 0) & (curr == 1))
    n10 = np.sum((prev == 1) & (curr == 0))
    n11 = np.sum((prev == 1) & (curr == 1))
    pi01 = n01 / max(n00 + n01, 1)
    pi11 = n11 / max(n10 + n11, 1)
    pi = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)
    ll_null = xlogy(n00 + n10, 1 - pi) + xlogy(n01 + n11, pi)
    ll_alt = (xlogy(n00, 1 - pi01) + xlogy(n01, pi01)
              + xlogy(n10, 1 - pi11) + xlogy(n11, pi11))
    lr_ind = float(max(-2.0 * (ll_null - ll_alt), 0.0))
    lr_uc, _ = kupiec_pof(e, level)
    lr_cc = lr_uc + lr_ind
    return lr_ind, float(stats.chi2.sf(lr_ind, 1)), lr_cc, float(stats.chi2.sf(lr_cc, 2))


def traffic_light(exceptions, level):
    """Basel zone using the cumulative binomial probability of the count."""
    x, T = int(np.sum(exceptions)), len(exceptions)
    cdf = stats.binom.cdf(x, T, 1.0 - level)
    if cdf < 0.95:
        return "green"
    if cdf < 0.9999:
        return "yellow"
    return "red"


# -------------------------------- ES tests --------------------------------- #
def acerbi_szekely_z2(losses, var, es, level):
    """Z2 in loss form: sum(L * I / (T * p * ES)) - 1.

    Expected value 0 when VaR and ES are correct. Positive values mean ES is
    underestimated. Acerbi and Szekely report about 0.70 as the 5% critical
    value at the 97.5% level across a wide range of tail shapes.
    """
    L, v, e = map(np.asarray, (losses, var, es))
    I = L > v
    T, p = len(L), 1.0 - level
    return float(np.sum(L * I / e) / (T * p) - 1.0)


def mcneil_frey(losses, var, es, n_boot=5000, seed=0):
    """One-sided bootstrap test that exceedance residuals L/ES - 1 have mean 0.

    Returns (mean residual, p-value, number of exceedances). A small p-value
    means losses beyond VaR are larger than the ES forecast says.
    """
    L, v, e = map(np.asarray, (losses, var, es))
    I = L > v
    res = L[I] / e[I] - 1.0
    if len(res) < 3:
        return float(res.mean()) if len(res) else np.nan, np.nan, int(len(res))
    rng = np.random.default_rng(seed)
    centred = res - res.mean()
    boot = rng.choice(centred, size=(n_boot, len(res)), replace=True).mean(axis=1)
    p = float(np.mean(boot >= res.mean()))
    return float(res.mean()), p, int(len(res))


def fz0_loss(returns, var, es, level):
    """Fissler-Ziegel FZ0 loss (Patton, Ziegel & Chen 2019). Lower is better.

    Written in return space: v = -VaR, e = -ES (both negative), alpha = 1 - level.
    """
    y = np.asarray(returns)
    v = -np.asarray(var)
    e = -np.maximum(np.asarray(es), 1e-10)  # keep e strictly negative
    a = 1.0 - level
    hit = (y <= v).astype(float)
    return -(1.0 / (a * e)) * hit * (v - y) + v / e + np.log(-e) - 1.0


# ---------------------------- rolling forecasts ---------------------------- #
def rolling_forecasts(returns: pd.Series, models: dict, window=1000,
                      refit_every=21, levels=(0.95, 0.99), verbose=True):
    """One-day-ahead VaR/ES for every model and level, out of sample.

    Returns a DataFrame indexed by forecast date with MultiIndex columns
    (model, level, "VaR" | "ES").
    """
    r = returns.to_numpy(dtype=float)
    dates = returns.index
    n = len(r)
    if n <= window + 50:
        raise ValueError(f"Need more than {window + 50} observations, got {n}.")

    cols = pd.MultiIndex.from_product([list(models), list(levels), ["VaR", "ES"]],
                                      names=["model", "level", "measure"])
    out = np.full((n - window, len(cols)), np.nan)
    fitted = {}
    t0 = time.time()
    refits = 0
    for i in range(window, n):
        hist = r[i - window:i]
        if (i - window) % refit_every == 0:
            refits += 1
            for name, m in models.items():
                try:
                    m.fit(hist)
                    fitted[name] = True
                except Exception:  # keep last good parameters
                    fitted.setdefault(name, False)
        row = []
        for name, m in models.items():
            if not fitted.get(name):
                row.extend([np.nan] * 2 * len(levels))
                continue
            fc = m.forecast(hist, levels)
            for p in levels:
                row.extend(fc[p])
        out[i - window] = row
        if verbose and (i - window) % 250 == 0:
            print(f"  day {i - window:>5}/{n - window}  refits={refits}  "
                  f"{time.time() - t0:5.1f}s")
    return pd.DataFrame(out, index=dates[window:], columns=cols)


def backtest_summary(forecasts: pd.DataFrame, returns: pd.Series) -> pd.DataFrame:
    """Every test for every (model, level). One row each."""
    realized = returns.reindex(forecasts.index)
    rows = []
    for model in forecasts.columns.get_level_values("model").unique():
        for level in forecasts[model].columns.get_level_values("level").unique():
            v = forecasts[(model, level, "VaR")]
            e = forecasts[(model, level, "ES")]
            ok = v.notna() & e.notna()
            y = realized[ok].to_numpy()
            L = -y
            vv, ee = v[ok].to_numpy(), e[ok].to_numpy()
            exc = L > vv
            lr_uc, p_uc = kupiec_pof(exc, level)
            _, p_ind, _, p_cc = christoffersen(exc, level)
            z2 = acerbi_szekely_z2(L, vv, ee, level)
            mf_mean, mf_p, _ = mcneil_frey(L, vv, ee)
            rows.append({
                "model": model, "level": level, "days": int(ok.sum()),
                "exceptions": int(exc.sum()),
                "expected": round((1 - level) * ok.sum(), 1),
                "exception_rate": exc.mean(),
                "kupiec_p": p_uc, "christoffersen_ind_p": p_ind, "cc_p": p_cc,
                "traffic_light": traffic_light(exc, level),
                "AS_Z2": z2, "MF_resid_mean": mf_mean, "MF_p": mf_p,
                "FZ0_loss": float(np.mean(fz0_loss(y, vv, ee, level))),
                "avg_VaR": float(vv.mean()), "avg_ES": float(ee.mean()),
            })
    df = pd.DataFrame(rows)
    df["passes_coverage"] = (df["kupiec_p"] > 0.05) & (df["cc_p"] > 0.05)
    df["FZ0_rank"] = df.groupby("level")["FZ0_loss"].rank().astype(int)
    return df.sort_values(["level", "FZ0_rank"]).reset_index(drop=True)


def exceptions_by_period(forecasts, returns, level, periods: dict) -> pd.DataFrame:
    """Exception counts inside named date windows, e.g. a crash."""
    realized = returns.reindex(forecasts.index)
    rows = {}
    for label, (a, b) in periods.items():
        mask = (forecasts.index >= a) & (forecasts.index <= b)
        if mask.sum() == 0:
            continue
        row = {"days": int(mask.sum()), "expected": round((1 - level) * mask.sum(), 1)}
        for model in forecasts.columns.get_level_values("model").unique():
            v = forecasts.loc[mask, (model, level, "VaR")]
            row[model] = int((-realized[mask] > v).sum())
        rows[label] = row
    return pd.DataFrame(rows).T
