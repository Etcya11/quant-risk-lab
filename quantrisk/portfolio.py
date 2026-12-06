"""
Portfolio risk: univariate GJR-GARCH-t per asset, DCC(1,1) correlations,
Euler risk decomposition and filtered-historical Monte Carlo.

DCC (Engle, 2002), estimated in two steps:
    Q[t] = (1 - a - b) * Qbar + a * z[t-1] z[t-1]' + b * Q[t-1]
    R[t] = diag(Q[t])^(-1/2) Q[t] diag(Q[t])^(-1/2)
where z are the standardised residuals of the univariate fits.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize

from .garch import filter_with_params, fit_garch


def _dcc_path(z, a, b, Qbar):
    n, k = z.shape
    Q = Qbar.copy()
    R = np.empty((n, k, k))
    for t in range(n):
        if t:
            zt = z[t - 1][:, None]
            Q = (1 - a - b) * Qbar + a * (zt @ zt.T) + b * Q
        d = 1.0 / np.sqrt(np.diag(Q))
        R[t] = Q * np.outer(d, d)
    zt = z[-1][:, None]
    Q_next = (1 - a - b) * Qbar + a * (zt @ zt.T) + b * Q
    d = 1.0 / np.sqrt(np.diag(Q_next))
    return R, Q_next * np.outer(d, d)


def fit_dcc(z):
    """Gaussian composite likelihood for (a, b). Returns a, b, R_next."""
    z = np.asarray(z, dtype=float)
    Qbar = np.corrcoef(z, rowvar=False)

    def nll(p):
        a, b = p
        if a < 0 or b < 0 or a + b >= 0.999:
            return 1e12
        R, _ = _dcc_path(z, a, b, Qbar)
        sign, logdet = np.linalg.slogdet(R)
        if np.any(sign <= 0):
            return 1e12
        quad = np.einsum("ti,tij,tj->t", z, np.linalg.inv(R), z)
        return 0.5 * np.sum(logdet + quad)

    res = minimize(nll, [0.02, 0.95], method="Nelder-Mead",
                   options={"xatol": 1e-5, "fatol": 1e-4, "maxiter": 400})
    a, b = res.x
    _, R_next = _dcc_path(z, a, b, Qbar)
    return float(a), float(b), R_next, Qbar


@dataclass
class PortfolioModel:
    weights: pd.Series
    fits: dict = field(default_factory=dict)
    sigma_next: pd.Series | None = None
    R_next: np.ndarray | None = None
    Qbar: np.ndarray | None = None
    dcc_a: float = np.nan
    dcc_b: float = np.nan
    Z: np.ndarray | None = None
    mu: np.ndarray | None = None

    @classmethod
    def fit(cls, returns: pd.DataFrame, weights: dict, window=None):
        w = pd.Series(weights, dtype=float)
        w = w / w.sum()
        r = returns[w.index]
        if window:
            r = r.iloc[-window:]
        m = cls(weights=w)
        Z, sig, mu = [], [], []
        for c in r.columns:
            f = fit_garch(r[c].to_numpy(), dist="t", asym=True)
            m.fits[c] = f
            _, _, h_next = filter_with_params(f, r[c].to_numpy())
            Z.append(f.std_resid)
            sig.append(np.sqrt(h_next))
            mu.append(f.mu)
        m.Z = np.column_stack(Z)
        m.sigma_next = pd.Series(sig, index=r.columns)
        m.mu = np.array(mu)
        m.dcc_a, m.dcc_b, m.R_next, m.Qbar = fit_dcc(m.Z)
        return m

    @property
    def cov_next(self):
        s = self.sigma_next.to_numpy()
        return self.R_next * np.outer(s, s)

    @property
    def corr_next(self):
        return pd.DataFrame(self.R_next, index=self.weights.index,
                            columns=self.weights.index)

    # ---------------- parametric (delta-normal) with Euler split ----------- #
    def parametric_var(self, level=0.99, cov=None):
        """Delta-normal 1-day VaR/ES and Euler component VaR.

        Component VaR_i = w_i * (Sigma w)_i / sigma_p * z, which sums exactly
        to total VaR (mean ignored at a 1-day horizon).
        """
        cov = self.cov_next if cov is None else cov
        w = self.weights.to_numpy()
        sp = float(np.sqrt(w @ cov @ w))
        z = stats.norm.ppf(level)
        var = sp * z
        es = sp * stats.norm.pdf(z) / (1 - level)
        marginal = cov @ w / sp * z
        comp = w * marginal
        table = pd.DataFrame({
            "weight": w, "vol_1d": np.sqrt(np.diag(cov)),
            "marginal_VaR": marginal, "component_VaR": comp,
            "pct_of_VaR": comp / var,
        }, index=self.weights.index)
        return {"VaR": var, "ES": es, "sigma_p": sp}, table

    # ---------------- filtered historical Monte Carlo ---------------------- #
    def simulate(self, horizon=10, n_sims=20_000, seed=0):
        """Joint bootstrap of standardised residual vectors.

        Sampling whole rows of Z keeps the cross-sectional dependence and the
        joint tails seen in the data; each asset then follows its own fitted
        GJR-GARCH recursion. Returns (horizon, n_sims, k) log returns.
        """
        rng = np.random.default_rng(seed)
        cols = list(self.weights.index)
        k = len(cols)
        Zs = (self.Z - self.Z.mean(0)) / self.Z.std(0, ddof=1)
        h = np.tile(self.sigma_next.to_numpy() ** 2, (n_sims, 1))
        P = np.array([[self.fits[c].omega, self.fits[c].alpha,
                       self.fits[c].gamma, self.fits[c].beta] for c in cols])
        out = np.empty((horizon, n_sims, k))
        for t in range(horizon):
            z = Zs[rng.integers(0, len(Zs), n_sims)]
            eps = np.sqrt(h) * z
            out[t] = self.mu + eps
            h = P[:, 0] + (P[:, 1] + P[:, 2] * (eps < 0)) * eps ** 2 + P[:, 3] * h
        return out

    def monte_carlo_var(self, horizon=1, level=0.99, n_sims=20_000, seed=0):
        """Portfolio VaR/ES and component ES from simulated paths.

        Component ES_i = E[-w_i * R_i | L_p >= VaR], which sums to total ES.
        """
        sims = self.simulate(horizon, n_sims, seed)
        asset_ret = np.exp(sims.sum(axis=0)) - 1.0          # (n_sims, k)
        w = self.weights.to_numpy()
        contrib = asset_ret * w
        loss = -contrib.sum(axis=1)
        var = float(np.quantile(loss, level))
        tail = loss >= var
        es = float(loss[tail].mean())
        comp = pd.Series(-contrib[tail].mean(axis=0), index=self.weights.index)
        return {"VaR": var, "ES": es, "horizon": horizon}, comp, loss


def portfolio_returns(returns: pd.DataFrame, weights: dict) -> pd.Series:
    """Daily-rebalanced portfolio log return series at constant weights."""
    w = pd.Series(weights, dtype=float)
    w = w / w.sum()
    simple = np.exp(returns[w.index]) - 1.0
    return np.log1p(simple @ w).rename("PORTFOLIO")
