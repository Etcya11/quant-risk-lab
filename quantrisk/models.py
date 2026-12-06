"""
Risk models with one shared interface.

    model.fit(returns)                        -> estimate parameters on a window
    model.forecast(history, levels)           -> {level: (VaR, ES)} for the next day
    model.simulate(history, horizon, n, rng)  -> (horizon, n) simulated log returns

VaR and ES are positive numbers expressed as a loss in daily log-return units
(0.025 means a 2.5% loss). `history` is the data available at the forecast
time; parameters are those from the most recent fit, so a backtest can refit
monthly and still update the volatility state every day.
"""
from __future__ import annotations

import numpy as np

from .garch import GarchFit, filter_with_params, fit_garch
from .innovations import (EmpiricalInnovation, EVTInnovation,
                          NormalInnovation, StudentTInnovation)


class RiskModel:
    name = "base"
    short = "base"

    def fit(self, returns):
        raise NotImplementedError

    def forecast(self, history, levels):
        raise NotImplementedError

    def simulate(self, history, horizon, n_sims, rng):
        raise NotImplementedError

    def describe(self) -> dict:
        return {}


# --------------------------------------------------------------------------- #
# 1. Constant-volatility Gaussian (the GBM model of the original script)
# --------------------------------------------------------------------------- #
class GaussianModel(RiskModel):
    name = "Gaussian (constant vol / GBM)"
    short = "GBM"

    def fit(self, returns):
        r = np.asarray(returns, dtype=float)
        self.window = len(r)
        self.mu, self.sigma = r.mean(), r.std(ddof=1)
        return self

    def forecast(self, history, levels):
        r = np.asarray(history, dtype=float)[-self.window:]
        mu, sigma = r.mean(), r.std(ddof=1)
        d = NormalInnovation()
        return {p: (-mu + sigma * d.loss_quantile(p), -mu + sigma * d.loss_es(p))
                for p in levels}

    def simulate(self, history, horizon, n_sims, rng):
        return self.mu + self.sigma * rng.standard_normal((horizon, n_sims))

    def describe(self):
        return {"mu": self.mu, "sigma": self.sigma}


# --------------------------------------------------------------------------- #
# 2. Historical simulation with a stationary block bootstrap for paths
# --------------------------------------------------------------------------- #
def stationary_bootstrap(data, horizon, n_sims, mean_block, rng):
    """Politis & Romano (1994) stationary bootstrap.

    Blocks start at random points and have geometric lengths with the given
    mean, so volatility clustering inside a block is preserved. mean_block=1
    reduces to the i.i.d. bootstrap used in the original script.
    """
    data = np.asarray(data, dtype=float)
    n = len(data)
    idx = np.empty((horizon, n_sims), dtype=np.int64)
    idx[0] = rng.integers(0, n, n_sims)
    if horizon > 1:
        new_block = rng.random((horizon - 1, n_sims)) < 1.0 / mean_block
        fresh = rng.integers(0, n, (horizon - 1, n_sims))
        for t in range(1, horizon):
            idx[t] = np.where(new_block[t - 1], fresh[t - 1], (idx[t - 1] + 1) % n)
    return data[idx]


class HistoricalSimulation(RiskModel):
    short = "HS"

    def __init__(self, mean_block: float = 10.0):
        self.mean_block = mean_block
        self.name = ("Historical simulation (block bootstrap)" if mean_block > 1
                     else "Historical simulation (iid bootstrap)")

    def fit(self, returns):
        self.data = np.asarray(returns, dtype=float)
        self.window = len(self.data)
        return self

    def forecast(self, history, levels):
        losses = -np.asarray(history, dtype=float)[-self.window:]
        out = {}
        for p in levels:
            q = float(np.quantile(losses, p))
            out[p] = (q, float(losses[losses >= q].mean()))
        return out

    def simulate(self, history, horizon, n_sims, rng):
        return stationary_bootstrap(self.data, horizon, n_sims, self.mean_block, rng)


# --------------------------------------------------------------------------- #
# 3. EWMA / RiskMetrics
# --------------------------------------------------------------------------- #
class EWMAModel(RiskModel):
    short = "EWMA"

    def __init__(self, lam: float = 0.94):
        self.lam = lam
        self.name = f"EWMA / RiskMetrics (lambda={lam})"

    def _variance(self, r):
        from scipy.signal import lfilter
        r = np.asarray(r, dtype=float)
        s0 = float(np.var(r[:30], ddof=1))
        x = (1 - self.lam) * r ** 2
        s = lfilter([1.0], [1.0, -self.lam], x, zi=[self.lam * s0])[0]
        return s[-1]  # variance for the day after the last observation

    def fit(self, returns):
        self.window = len(returns)
        self.last_var = self._variance(returns)
        return self

    def forecast(self, history, levels):
        sigma = np.sqrt(self._variance(np.asarray(history)[-self.window:]))
        d = NormalInnovation()
        return {p: (sigma * d.loss_quantile(p), sigma * d.loss_es(p)) for p in levels}

    def simulate(self, history, horizon, n_sims, rng):
        s2 = np.full(n_sims, self._variance(np.asarray(history)[-self.window:]))
        out = np.empty((horizon, n_sims))
        for t in range(horizon):
            r = np.sqrt(s2) * rng.standard_normal(n_sims)
            out[t] = r
            s2 = self.lam * s2 + (1 - self.lam) * r ** 2
        return out


# --------------------------------------------------------------------------- #
# 4-8. GARCH family: GARCH-N, GARCH-t, GJR-GARCH-t, FHS, conditional EVT
# --------------------------------------------------------------------------- #
class GarchModel(RiskModel):
    """GARCH-type volatility with a choice of innovation distribution.

    innovation = "param" uses the likelihood distribution (normal or t),
                 "fhs"   bootstraps the fitted standardised residuals,
                 "evt"   uses an empirical body with a GPD tail.
    """

    def __init__(self, dist="normal", asym=False, innovation="param",
                 name=None, short=None):
        self.dist, self.asym, self.innovation = dist, asym, innovation
        base = ("GJR-GARCH" if asym else "GARCH") + ("-t" if dist == "t" else "-N")
        self.name = name or base
        self.short = short or base

    def fit(self, returns):
        r = np.asarray(returns, dtype=float)
        self.window = len(r)
        self.fit_: GarchFit = fit_garch(r, dist=self.dist, asym=self.asym)
        z = self.fit_.std_resid
        if self.innovation == "fhs":
            self.innov = EmpiricalInnovation(z)
        elif self.innovation == "evt":
            self.innov = EVTInnovation(z)
        elif self.dist == "t":
            self.innov = StudentTInnovation(self.fit_.nu)
        else:
            self.innov = NormalInnovation()
        return self

    def next_sigma(self, history):
        _, _, h_next = filter_with_params(self.fit_, np.asarray(history)[-self.window:])
        return np.sqrt(h_next)

    def forecast(self, history, levels):
        s = self.next_sigma(history)
        mu = self.fit_.mu
        return {p: (-mu + s * self.innov.loss_quantile(p),
                    -mu + s * self.innov.loss_es(p)) for p in levels}

    def simulate(self, history, horizon, n_sims, rng):
        f = self.fit_
        h = np.full(n_sims, self.next_sigma(history) ** 2)
        out = np.empty((horizon, n_sims))
        for t in range(horizon):
            eps = np.sqrt(h) * self.innov.sample(n_sims, rng)
            out[t] = f.mu + eps
            h = f.omega + (f.alpha + f.gamma * (eps < 0)) * eps ** 2 + f.beta * h
        return out

    def describe(self):
        d = self.fit_.as_dict()
        if isinstance(self.innov, EVTInnovation):
            d.update(gpd_xi=self.innov.xi, gpd_beta=self.innov.beta)
        return d


def model_zoo(names=None):
    """All models, keyed by short name. Pass a list of short names to subset."""
    zoo = {
        "GBM": GaussianModel(),
        "HS": HistoricalSimulation(mean_block=10),
        "EWMA": EWMAModel(0.94),
        "GARCH-N": GarchModel("normal", False),
        "GARCH-t": GarchModel("t", False),
        "GJR-GARCH-t": GarchModel("t", True),
        "FHS": GarchModel("t", True, "fhs",
                          name="Filtered HS (GJR-GARCH + bootstrap residuals)", short="FHS"),
        "EVT": GarchModel("t", True, "evt",
                          name="Conditional EVT (GJR-GARCH + GPD tail)", short="EVT"),
    }
    if names:
        missing = set(names) - set(zoo)
        if missing:
            raise KeyError(f"Unknown models: {sorted(missing)}. Choose from {list(zoo)}")
        zoo = {k: zoo[k] for k in names}
    return zoo
