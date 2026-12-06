"""
Standardised innovation distributions (mean 0, variance 1).

Every distribution answers three questions on the LOSS side (loss = -z):
    loss_quantile(level)  -> q such that P(-z <= q) = level
    loss_es(level)        -> E[-z | -z >= q]
    sample(size, rng)     -> draws of z
"""
from __future__ import annotations

import numpy as np
from scipy import stats


class NormalInnovation:
    name = "normal"

    def loss_quantile(self, level):
        return stats.norm.ppf(level)

    def loss_es(self, level):
        q = stats.norm.ppf(level)
        return stats.norm.pdf(q) / (1.0 - level)

    def sample(self, size, rng):
        return rng.standard_normal(size)


class StudentTInnovation:
    """Student-t with nu degrees of freedom, rescaled to unit variance."""
    name = "t"

    def __init__(self, nu: float):
        if nu <= 2:
            raise ValueError("nu must exceed 2 for a finite variance")
        self.nu = float(nu)
        self.scale = np.sqrt((nu - 2.0) / nu)

    def loss_quantile(self, level):
        return stats.t.ppf(level, self.nu) * self.scale

    def loss_es(self, level):
        nu = self.nu
        x = stats.t.ppf(level, nu)
        es_std_t = stats.t.pdf(x, nu) / (1.0 - level) * (nu + x ** 2) / (nu - 1.0)
        return es_std_t * self.scale

    def sample(self, size, rng):
        return rng.standard_t(self.nu, size) * self.scale


class EmpiricalInnovation:
    """Bootstrap of standardised residuals (filtered historical simulation)."""
    name = "empirical"

    def __init__(self, z):
        z = np.asarray(z, dtype=float)
        z = z[np.isfinite(z)]
        # Re-standardise so sampling noise in the fit does not leak into scale.
        self.z = (z - z.mean()) / z.std(ddof=1)
        self.losses = np.sort(-self.z)

    def loss_quantile(self, level):
        return float(np.quantile(self.losses, level))

    def loss_es(self, level):
        q = self.loss_quantile(level)
        return float(self.losses[self.losses >= q].mean())

    def sample(self, size, rng):
        return rng.choice(self.z, size=size, replace=True)


class EVTInnovation:
    """Empirical body with a Generalised Pareto loss tail (McNeil & Frey, 2000).

    Exceedances of the standardised loss over the u = threshold_q quantile are
    fitted with a GPD. For levels beyond the threshold the GPD gives
        VaR_p = u + (b/xi) * (((n/N_u) * (1-p))^(-xi) - 1)
        ES_p  = VaR_p / (1-xi) + (b - xi*u) / (1-xi)
    """
    name = "evt"

    def __init__(self, z, threshold_q: float = 0.90):
        self.emp = EmpiricalInnovation(z)
        losses = self.emp.losses
        self.n = len(losses)
        self.u = float(np.quantile(losses, threshold_q))
        exc = losses[losses > self.u] - self.u
        self.n_u = len(exc)
        xi, _, beta = stats.genpareto.fit(exc, floc=0.0)
        # Keep xi in a range where ES exists and the fit is not degenerate.
        self.xi = float(np.clip(xi, -0.45, 0.80))
        self.beta = float(beta)
        self.tail_prob = self.n_u / self.n

    def loss_quantile(self, level):
        if 1.0 - level >= self.tail_prob:
            return self.emp.loss_quantile(level)
        ratio = (self.n / self.n_u) * (1.0 - level)
        if abs(self.xi) < 1e-6:
            return self.u - self.beta * np.log(ratio)
        return self.u + self.beta / self.xi * (ratio ** (-self.xi) - 1.0)

    def loss_es(self, level):
        if 1.0 - level >= self.tail_prob:
            return self.emp.loss_es(level)
        q = self.loss_quantile(level)
        return q / (1.0 - self.xi) + (self.beta - self.xi * self.u) / (1.0 - self.xi)

    def sample(self, size, rng):
        z = self.emp.sample(size, rng)
        loss = -z
        tail = loss > self.u
        k = int(np.sum(tail))
        if k:
            loss[tail] = self.u + stats.genpareto.rvs(
                self.xi, loc=0.0, scale=self.beta, size=k, random_state=rng)
        return -loss
