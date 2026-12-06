"""
GJR-GARCH(1,1) estimation from scratch.

    r[t]   = mu + eps[t],     eps[t] = sqrt(h[t]) * z[t]
    h[t]   = omega + (alpha + gamma * 1{eps[t-1] < 0}) * eps[t-1]^2 + beta * h[t-1]

gamma = 0 gives the plain GARCH(1,1). z[t] is either standard normal or a
Student-t rescaled to unit variance. Parameters are estimated by maximum
likelihood. The variance recursion is run through scipy.signal.lfilter, so one
likelihood evaluation is a vectorised C loop rather than a Python loop.

Returns are scaled by 100 internally (percent units) because optimisers behave
far better when omega is O(0.01) instead of O(1e-6). All public outputs are
converted back to decimal units.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.special import gammaln

SCALE = 100.0


def variance_filter(eps, omega, alpha, gamma, beta, h0):
    """Conditional variances h[0..n-1] given residuals eps and starting h0.

    h[t] depends only on information up to t-1, so h[t] is the one-step-ahead
    forecast made at the close of day t-1.
    """
    eps = np.asarray(eps, dtype=float)
    n = len(eps)
    h = np.empty(n)
    h[0] = h0
    if n > 1:
        e2 = eps[:-1] ** 2
        x = omega + alpha * e2 + gamma * e2 * (eps[:-1] < 0)
        h[1:] = lfilter([1.0], [1.0, -beta], x, zi=[beta * h0])[0]
    return np.maximum(h, 1e-12)


def next_variance(eps_last, h_last, omega, alpha, gamma, beta):
    """One-step-ahead variance h[T+1] from the final residual and variance.

    The original script started its simulation at h[T] and ignored eps[T];
    this is the corrected step.
    """
    lev = gamma * (eps_last < 0)
    return omega + (alpha + lev) * eps_last ** 2 + beta * h_last


def _nll(params, x, dist, asym, h0):
    if dist == "t":
        mu, omega, alpha, gamma, beta, nu = params
    else:
        mu, omega, alpha, gamma, beta = params
        nu = None
    if not asym:
        gamma = 0.0
    eps = x - mu
    h = variance_filter(eps, omega, alpha, gamma, beta, h0)
    if dist == "t":
        z2 = eps ** 2 / h
        ll = (gammaln((nu + 1) / 2) - gammaln(nu / 2)
              - 0.5 * np.log(np.pi * (nu - 2))
              - 0.5 * np.log(h)
              - (nu + 1) / 2 * np.log1p(z2 / (nu - 2)))
    else:
        ll = -0.5 * (np.log(2 * np.pi) + np.log(h) + eps ** 2 / h)
    val = -np.sum(ll)
    return val if np.isfinite(val) else 1e12


@dataclass
class GarchFit:
    mu: float
    omega: float
    alpha: float
    gamma: float
    beta: float
    nu: float | None
    dist: str
    asym: bool
    loglik: float
    h: np.ndarray = field(repr=False)          # fitted conditional variances (decimal)
    std_resid: np.ndarray = field(repr=False)  # standardised residuals z[t]

    @property
    def persistence(self) -> float:
        return self.alpha + 0.5 * self.gamma + self.beta

    @property
    def unconditional_variance(self) -> float:
        return self.omega / max(1e-8, 1.0 - self.persistence)

    def as_dict(self) -> dict:
        return {
            "mu": self.mu, "omega": self.omega, "alpha": self.alpha,
            "gamma": self.gamma, "beta": self.beta, "nu": self.nu,
            "persistence": self.persistence, "loglik": self.loglik,
        }


def fit_garch(returns, dist: str = "normal", asym: bool = False) -> GarchFit:
    """Maximum-likelihood fit of GARCH(1,1) / GJR-GARCH(1,1), normal or t."""
    if dist not in ("normal", "t"):
        raise ValueError("dist must be 'normal' or 't'")
    x = np.asarray(returns, dtype=float) * SCALE
    var0 = float(np.var(x, ddof=1))
    h0 = var0

    bounds = [(-1.0 * abs(x.mean()) - 1.0, abs(x.mean()) + 1.0),
              (1e-6, 10 * var0), (0.0, 0.5),
              (0.0 if asym else 0.0, 0.5 if asym else 0.0), (0.0, 0.9999)]
    if dist == "t":
        bounds.append((2.05, 100.0))

    def stationarity(p):
        return 0.9999 - p[2] - 0.5 * p[3] - p[4]

    best = None
    for a0, b0 in [(0.05, 0.90), (0.10, 0.85), (0.03, 0.95)]:
        g0 = 0.05 if asym else 0.0
        a_start = a0 / 2 if asym else a0
        p0 = [x.mean(), var0 * (1 - a0 - b0), a_start, g0, b0]
        if dist == "t":
            p0.append(8.0)
        res = minimize(_nll, np.array(p0), args=(x, dist, asym, h0),
                       method="SLSQP", bounds=bounds,
                       constraints=[{"type": "ineq", "fun": stationarity}],
                       options={"maxiter": 500, "ftol": 1e-9})
        if best is None or res.fun < best.fun:
            best = res
    if not np.isfinite(best.fun) or best.fun >= 1e12:
        raise RuntimeError(f"GARCH estimation failed: {best.message}")

    p = best.x
    mu, omega, alpha, gamma, beta = p[:5]
    nu = float(p[5]) if dist == "t" else None
    if not asym:
        gamma = 0.0
    eps = x - mu
    h = variance_filter(eps, omega, alpha, gamma, beta, h0)
    # Log-likelihood in decimal units (shift by n*log(SCALE)) so it is comparable.
    loglik = -best.fun + len(x) * np.log(SCALE)
    return GarchFit(
        mu=mu / SCALE, omega=omega / SCALE ** 2, alpha=alpha, gamma=gamma,
        beta=beta, nu=nu, dist=dist, asym=asym, loglik=loglik,
        h=h / SCALE ** 2, std_resid=eps / np.sqrt(h),
    )


def filter_with_params(fit: GarchFit, returns):
    """Run the fitted recursion over new data with parameters held fixed.

    Returns (h, eps, h_next) in decimal units, where h_next is the forecast
    variance for the day after the last observation.
    """
    r = np.asarray(returns, dtype=float)
    eps = r - fit.mu
    h0 = float(np.var(r, ddof=1))
    h = variance_filter(eps, fit.omega, fit.alpha, fit.gamma, fit.beta, h0)
    h_next = next_variance(eps[-1], h[-1], fit.omega, fit.alpha, fit.gamma, fit.beta)
    return h, eps, float(h_next)
