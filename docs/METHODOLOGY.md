# Methodology

## 1. Returns and conventions

Daily log returns `r[t] = ln(P[t] / P[t-1])` from adjusted closes. VaR and ES are reported as **positive losses**: a 99% VaR of 0.025 means a 1% chance of losing more than 2.5% the next day. ES is the average loss on the days VaR is breached.

## 2. Volatility models

### GJR-GARCH(1,1)

```
r[t]  = mu + eps[t],      eps[t] = sqrt(h[t]) * z[t]
h[t]  = omega + (alpha + gamma * 1{eps[t-1] < 0}) * eps[t-1]^2 + beta * h[t-1]
```

`gamma > 0` is the leverage effect: bad news raises volatility more than good news of the same size. `gamma = 0` is plain GARCH(1,1). Stationarity requires `alpha + gamma/2 + beta < 1`.

**Estimation.** Maximum likelihood with SLSQP, three starting points, stationarity as an inequality constraint. Returns are scaled by 100 internally so that `omega` is of order 0.01 instead of 1e-6, which keeps the optimiser well-conditioned. Innovations are either standard normal or Student-t rescaled to unit variance:

```
log f(z) = lnG((nu+1)/2) - lnG(nu/2) - 0.5 ln(pi (nu-2)) - (nu+1)/2 ln(1 + z^2/(nu-2))
```

**Fast filtering.** The recursion is linear in `h` given the residuals, so it is evaluated as an IIR filter with `scipy.signal.lfilter(b=[1], a=[1, -beta], x, zi=[beta*h0])` where `x[t] = omega + (alpha + gamma*1{eps<0}) * eps[t-1]^2`.

**Forecast.** The next-day variance is `h[T+1] = omega + (alpha + gamma*1{eps[T]<0}) eps[T]^2 + beta h[T]`. The original prototype simulated from `h[T]`, skipping this step.

### EWMA (RiskMetrics)

`s2[t] = lambda * s2[t-1] + (1 - lambda) * r[t-1]^2` with lambda = 0.94, zero mean, normal quantiles. Equivalent to an IGARCH with no constant.

## 3. Tail models

| Distribution | Loss quantile q | Expected shortfall |
|---|---|---|
| Normal | `Phi^-1(p)` | `phi(q) / (1-p)` |
| Scaled Student-t | `t_nu^-1(p) * s`, `s = sqrt((nu-2)/nu)` | `s * f_nu(x)/(1-p) * (nu + x^2)/(nu-1)`, `x = t_nu^-1(p)` |
| Empirical (FHS) | sample quantile of standardised residuals | mean beyond q |
| EVT (GPD tail) | `u + (b/xi) * ((n/N_u (1-p))^-xi - 1)` | `q/(1-xi) + (b - xi u)/(1-xi)` |

Conditional VaR for the GARCH family is `-mu + sigma[T+1] * q`, and the same scaling holds for ES.

For EVT the threshold `u` is the 90th percentile of standardised losses, the GPD is fitted to exceedances by maximum likelihood, and `xi` is clipped to [-0.45, 0.8] so ES exists.

## 4. Rolling backtest design

* Estimation window: 1,000 days (about four years).
* Parameters re-estimated every 21 trading days; between refits the fitted recursion is run forward every day, so volatility still reacts to new shocks. This mirrors how desks run models (monthly recalibration, daily marking) and makes the backtest about 20 times faster than daily refits.
* Forecast for day t uses `r[t-1000 .. t-1]` only.
* If an optimisation fails, the last good parameters are kept and the failure does not create a gap.

## 5. Tests

**Kupiec POF.** With `x` exceptions out of `T` days and target rate `p`:
`LR_uc = -2 [ (T-x) ln(1-p) + x ln p - (T-x) ln(1-x/T) - x ln(x/T) ] ~ chi2(1)`.

**Christoffersen independence.** Counts transitions `n_ij` from state i to j in the exception sequence and compares a first-order Markov chain against independence: `LR_ind ~ chi2(1)`. Conditional coverage is `LR_cc = LR_uc + LR_ind ~ chi2(2)`.

**Basel traffic light.** Zone from the binomial CDF of the exception count: green below 95%, yellow below 99.99%, red otherwise. At 250 days and 99% this gives the familiar 0 to 4 / 5 to 9 / 10+ boundaries (tested).

**Acerbi-Szekely Z2.** `Z2 = sum(L[t] * I[t] / ES[t]) / (T (1-p)) - 1`. Zero in expectation under a correct model; positive values mean ES is too small. Acerbi and Szekely (2014) show a critical value of about 0.7 at the 5% level is stable across tail shapes.

**McNeil-Frey.** On exception days the residuals `L/ES - 1` should have mean 0. One-sided bootstrap p-value on the centred residuals.

**FZ0 loss (Patton, Ziegel and Chen 2019).** With `v = -VaR`, `e = -ES`, `a = 1-p`:
`L = -(1/(a e)) 1{y <= v} (v - y) + v/e + ln(-e) - 1`. It is strictly consistent for the (VaR, ES) pair, so the true forecast has the lowest expected score. Used to rank models.

## 6. Portfolio

1. Fit GJR-GARCH-t to each asset and collect standardised residuals `z[t]`.
2. DCC(1,1): `Q[t] = (1-a-b) Qbar + a z[t-1] z[t-1]' + b Q[t-1]`, `R[t] = diag(Q)^-1/2 Q diag(Q)^-1/2`, with (a, b) by Gaussian composite likelihood.
3. One-day covariance forecast `Sigma = D R D` with `D = diag(sigma[T+1])`.
4. **Delta-normal VaR and Euler decomposition.** `VaR = z_p sqrt(w' Sigma w)`; component `VaR_i = w_i (Sigma w)_i / sigma_p * z_p`, which sums exactly to total VaR.
5. **Filtered historical Monte Carlo.** Sample whole rows of standardised residuals, which keeps the cross-sectional dependence and joint tails, and push them through each asset's GARCH recursion. Component ES is `E[-w_i R_i | L_p >= VaR]`, which sums to total ES.

## 7. Stress testing

* Historical replay of named crisis windows with today's weights (buy and hold): return, max drawdown, worst day, worst asset.
* Worst observed 1, 5, 10 and 21-day windows.
* Hypothetical shocks per asset or market-wide.
* Volatility and correlation grid: vols scaled by k, correlations moved toward 1 by `rho' = rho + s (1 - rho)`.

## 8. Limitations

* Single-regime models: structural breaks are handled only through the rolling window.
* DCC parameters use a Gaussian likelihood; the joint FHS simulation uses unconditional cross-sectional dependence.
* Daily rebalanced constant weights; no transaction costs, liquidity horizon or FX.
* Yahoo Finance adjusted prices can contain errors; the cache makes runs reproducible once data is pulled.

## References

* Bollerslev (1986), Generalized autoregressive conditional heteroskedasticity.
* Glosten, Jagannathan and Runkle (1993), On the relation between expected value and volatility.
* Kupiec (1995), Techniques for verifying the accuracy of risk measurement models.
* Christoffersen (1998), Evaluating interval forecasts.
* McNeil and Frey (2000), Estimation of tail-related risk measures for heteroscedastic financial time series: an extreme value approach.
* Engle (2002), Dynamic conditional correlation.
* Politis and Romano (1994), The stationary bootstrap.
* Acerbi and Szekely (2014), Backtesting expected shortfall.
* Patton, Ziegel and Chen (2019), Dynamic semiparametric models for expected shortfall (and Value-at-Risk).
