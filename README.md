# Quant Risk Lab

**A market-risk engine that forecasts Value-at-Risk and Expected Shortfall with eight models, then proves which ones work using rolling out-of-sample backtests and formal statistical tests.**

Built for Indian equities (NIFTY 50 and a 7-stock portfolio) with a US preset included. Everything runs from one YAML config and produces a self-contained HTML report, CSV tables and an interactive Streamlit dashboard.

![Backtest panels](docs/img/backtest_panels_99.png)

---

## Why this project

Most Monte Carlo stock projects simulate prices and stop there. A risk model is only useful if its forecasts hold up on data it has never seen. This project:

1. Implements the volatility models used in practice, including a from-scratch GJR-GARCH estimator validated against the `arch` library.
2. Forecasts 1-day VaR and ES every day out of sample, refitting on a rolling window with no look-ahead.
3. Judges every model with coverage tests (Kupiec, Christoffersen, Basel traffic light), ES tests (Acerbi-Szekely, McNeil-Frey) and a strictly consistent scoring rule (Fissler-Ziegel FZ0) to rank them.
4. Scales to a portfolio with DCC correlations, Euler risk attribution, filtered historical Monte Carlo and stress testing.

## Models

| Short name | Model | Volatility | Tail |
|---|---|---|---|
| `GBM` | Constant-volatility Gaussian (geometric Brownian motion) | constant | normal |
| `HS` | Historical simulation, stationary block bootstrap for paths | none | empirical |
| `EWMA` | RiskMetrics, lambda = 0.94 | exponential smoothing | normal |
| `GARCH-N` | GARCH(1,1) | conditional | normal |
| `GARCH-t` | GARCH(1,1) | conditional | Student-t |
| `GJR-GARCH-t` | GJR-GARCH(1,1), leverage effect | asymmetric | Student-t |
| `FHS` | Filtered historical simulation | GJR-GARCH | bootstrapped residuals |
| `EVT` | Conditional EVT (McNeil & Frey 2000) | GJR-GARCH | empirical body + GPD tail |

All models share one interface: `fit()`, `forecast()` (next-day VaR/ES) and `simulate()` (multi-day paths), so adding a model is one class.

## Backtesting

| Test | Question it answers |
|---|---|
| Kupiec POF | Is the exception rate equal to 1 minus the confidence level? |
| Christoffersen independence | Do exceptions cluster in time? |
| Christoffersen conditional coverage | Both of the above, jointly |
| Basel traffic light | Green / yellow / red zone from the binomial distribution |
| Acerbi-Szekely Z2 | Is ES large enough? (0 if correct, above ~0.7 means too small) |
| McNeil-Frey | Do losses beyond VaR exceed the ES forecast on average? |
| FZ0 loss | Which model gives the best joint VaR/ES forecast? (lower is better) |

## Sample results

## Results: NIFTY 50, 2019 to 2026

Rolling out-of-sample backtest over about 1,940 trading days (forecasts start after a 1,000-day estimation window from January 2015). Every forecast uses only data available the day before.

**99% 1-day VaR on the NIFTY 50 index (19.4 exceptions expected):**

| Model | Exceptions | Kupiec p | Christoffersen CC p | Basel zone | AS Z2 | FZ0 rank |
|---|---|---|---|---|---|---|
| FHS | 25 | 0.223 | 0.343 | green | 0.35 | 1 |
| EVT | 24 | 0.314 | 0.446 | green | 0.31 | 2 |
| GJR-GARCH-t | 30 | 0.025 | 0.051 | yellow | 0.68 | 3 |
| GARCH-t | 30 | 0.025 | 0.051 | yellow | 0.68 | 4 |
| EWMA | 39 | 0.000 | 0.000 | red | 1.38 | 5 |
| GARCH-N | 36 | 0.001 | 0.002 | yellow | 1.28 | 6 |
| HS | 27 | 0.103 | 0.000 | yellow | 0.57 | 7 |
| GBM | 36 | 0.001 | 0.000 | yellow | 1.84 | 8 |

**99% VaR exceptions by market regime:**

| Period | Days | Expected | GBM | HS | EWMA | GARCH-N | GJR-GARCH-t | FHS | EVT |
|---|---|---|---|---|---|---|---|---|---|
| COVID crash (Feb to May 2020) | 77 | 0.8 | 16 | 16 | 7 | 8 | 7 | 7 | 7 |
| Calm bull market (2021) | 248 | 2.5 | 3 | 2 | 5 | 5 | 4 | 3 | 4 |
| Rate shock (H1 2022) | 123 | 1.2 | 2 | 1 | 3 | 4 | 3 | 1 | 1 |
| FPI sell-off (Oct 2024 to Mar 2025) | 124 | 1.2 | 1 | 0 | 2 | 2 | 0 | 0 | 0 |

What this shows:

* **Only filtered historical simulation (FHS) and conditional EVT pass both the Kupiec and Christoffersen tests at 95% and 99%.** Both pair GJR-GARCH volatility with a tail taken from the data instead of an assumed distribution, and they rank first and second on the FZ0 score.
* **The constant-volatility GBM model underestimates tail risk.** It breaches 99% VaR 36 times against 19 expected and has the worst ES score (Z2 = 1.84). During the COVID crash it breached 16 times in 77 days, when fewer than 1 breach was expected.
* **Historical simulation gets the count roughly right but fails independence** (Christoffersen p = 0.000): it reacts slowly to volatility spikes, so its breaches arrive in clusters, exactly when they hurt most.
* **Normal tails fail even with good volatility dynamics.** GARCH-N and EWMA react to volatility but still land in the yellow and red zones, with Z2 above 1.2.

**Portfolio (7 NIFTY stocks):**

* 1-day 99% VaR of 2.26% and ES of 2.95% from filtered historical Monte Carlo. The delta-normal model gives a similar VaR (2.28%) but understates ES at 2.61%, missing about 11% of the tail loss.
* Risk attribution: INFY is 15% of the weight but 22.6% of VaR; ITC is 10% of the weight but only 5.7%.
* Replaying the COVID crash on today's weights loses 37.2%, with a worst single day of -12.7%. At the portfolio level, GJR-GARCH-t, FHS and EVT pass conditional coverage at 99%, while GBM, EWMA, GARCH-N and HS are rejected.

| | |
|---|---|
| ![](docs/img/exceptions_99.png) | ![](docs/img/component_risk.png) |
| ![](docs/img/fan_chart.png) | ![](docs/img/dcc_correlation.png) |

## Quick start

```bash
git clone https://github.com/Adi07289/quant-risk-lab.git
cd quant-risk-lab
pip install -r requirements.txt

# Full pipeline on real NIFTY data -> reports/nifty/report.html
python -m quantrisk run --config configs/nifty.yaml

# Offline demo on the synthetic market, smaller settings (under a minute)
python -m quantrisk run --config configs/nifty.yaml --synthetic --fast

# Backtest table only
python -m quantrisk backtest --config configs/us.yaml

# Interactive dashboard
streamlit run app/streamlit_app.py

# Tests (23 tests, ~6 s)
pytest
```

## Using it as a library

```python
from quantrisk.data import load_prices, log_returns
from quantrisk.models import model_zoo
from quantrisk.backtest import rolling_forecasts, backtest_summary

r = log_returns(load_prices("^NSEI", "2015-01-01"))["^NSEI"]
fc = rolling_forecasts(r, model_zoo(["GBM", "GJR-GARCH-t", "EVT"]), window=1000)
print(backtest_summary(fc, r))
```

## Project structure

```
quant-risk-lab/
├── quantrisk/
│   ├── garch.py         GJR-GARCH(1,1) MLE from scratch, vectorised variance filter
│   ├── innovations.py   normal, Student-t, empirical (FHS) and EVT/GPD tails
│   ├── models.py        8 models behind one fit / forecast / simulate interface
│   ├── backtest.py      rolling engine + Kupiec, Christoffersen, Basel, AS, MF, FZ0
│   ├── simulation.py    multi-day Monte Carlo scenarios and path metrics
│   ├── portfolio.py     DCC(1,1), Euler component VaR/ES, joint FHS Monte Carlo
│   ├── stress.py        historical replay, worst windows, shocks, vol/corr grid
│   ├── report.py        self-contained HTML report and PNG charts
│   ├── pipeline.py      end-to-end run used by CLI and dashboard
│   ├── data.py          Yahoo Finance loader with cache, synthetic market
│   └── cli.py           python -m quantrisk ...
├── app/streamlit_app.py interactive dashboard
├── configs/             nifty.yaml, us.yaml
├── tests/               pytest suite incl. validation against the arch library
├── docs/METHODOLOGY.md  maths, design decisions, limitations
└── reports/             generated output (sample synthetic run included)
```

## Engineering notes

* **Speed.** The GARCH variance recursion runs through `scipy.signal.lfilter`, so a likelihood evaluation is a C loop. One GJR-GARCH-t fit on 1,000 days takes about 0.06 s, and the full 8-model rolling backtest over ~1,940 days runs in under a minute.
* **Validation.** Parameter estimates match `arch` to about 0.01; Student-t ES is checked against numerical integration; EVT tail quantiles are checked against a known t distribution; the coverage tests are checked against closed-form values and Basel zone boundaries.
* **Bug fixed from the original prototype.** The first version started GARCH simulations from today's variance h[T] and ignored today's shock. The correct one-step forecast is `h[T+1] = omega + (alpha + gamma * 1{eps<0}) * eps[T]^2 + beta * h[T]`, which has its own regression test.
* **No look-ahead.** Each forecast for day t uses only returns up to t-1; a test checks the first forecast date.

See [docs/METHODOLOGY.md](docs/METHODOLOGY.md) for the maths and design choices.

## Disclaimer

Educational risk-modelling project. Model outputs are scenario distributions, not price predictions or investment advice.

## License

MIT
