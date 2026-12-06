"""
End-to-end pipeline used by both the CLI and the dashboard.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .backtest import backtest_summary, exceptions_by_period, rolling_forecasts
from .data import load_prices, log_returns, synthetic_prices
from .models import model_zoo
from .portfolio import PortfolioModel, portfolio_returns
from .simulation import run_scenarios
from .stress import historical_replay, hypothetical_shocks, vol_corr_grid, worst_windows


def load_config(path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def get_prices(cfg: dict, synthetic: bool | None = None) -> tuple[pd.DataFrame, bool]:
    d = cfg["data"]
    tickers = list(dict.fromkeys([cfg["backtest"]["target"], *cfg["portfolio"]["weights"]]))
    use_synth = d.get("synthetic", False) if synthetic is None else synthetic
    if use_synth:
        return synthetic_prices(tickers, start=d["start"], end=d.get("end") or "2026-11-30"), True
    return load_prices(tickers, d["start"], d.get("end")), False


def run_all(cfg: dict, synthetic: bool | None = None, verbose=True) -> dict:
    t0 = time.time()
    log = print if verbose else (lambda *a, **k: None)
    prices, is_synth = get_prices(cfg, synthetic)
    rets = log_returns(prices)
    bt, sim, pf, st = cfg["backtest"], cfg["simulation"], cfg["portfolio"], cfg["stress"]
    levels = tuple(bt["levels"])
    target = bt["target"]
    weights = pf["weights"]
    out = {"config": cfg, "synthetic": is_synth, "prices": prices, "returns": rets}

    # 1. Rolling out-of-sample backtest on the target series
    log(f"[1/5] Rolling backtest on {target} ({len(rets)} days, window {bt['window']})")
    fc = rolling_forecasts(rets[target], model_zoo(bt.get("models")), bt["window"],
                           bt["refit_every"], levels, verbose)
    out["forecasts"] = fc
    out["backtest"] = backtest_summary(fc, rets[target])
    out["periods"] = {lv: exceptions_by_period(fc, rets[target], lv, bt.get("periods", {}))
                      for lv in levels}

    # 2. Same backtest on the constant-weight portfolio
    if bt.get("include_portfolio", True):
        log("[2/5] Rolling backtest on the portfolio return series")
        prets = portfolio_returns(rets, weights)
        out["portfolio_returns"] = prets
        pfc = rolling_forecasts(prets, model_zoo(bt.get("models")), bt["window"],
                                bt["refit_every"], levels, verbose)
        out["portfolio_forecasts"] = pfc
        out["portfolio_backtest"] = backtest_summary(pfc, prets)

    # 3. Multi-horizon Monte Carlo scenarios
    log(f"[3/5] Monte Carlo: {sim['n_sims']:,} paths x {sim['horizon']} days")
    paths, table, params = run_scenarios(
        prices[sim.get("target", target)], model_zoo(sim.get("models")),
        sim["horizon"], sim["n_sims"], sim.get("fit_window"), sim["level"],
        sim["loss_threshold"], cfg.get("seed", 42))
    out.update(sim_paths=paths, sim_table=table, sim_params=params)

    # 4. Portfolio: DCC, component VaR, filtered-HS Monte Carlo
    log("[4/5] Portfolio model: GJR-GARCH-t per asset + DCC(1,1)")
    pm = PortfolioModel.fit(rets, weights, pf.get("window"))
    lvl = pf["level"]
    param, comp = pm.parametric_var(lvl)
    mc = {}
    for h in pf.get("mc_horizons", [1, 10]):
        res, comp_es, loss = pm.monte_carlo_var(h, lvl, pf.get("n_sims", 20_000), cfg.get("seed", 42))
        mc[h] = {"summary": res, "component_ES": comp_es, "losses": loss}
    out.update(pm=pm, param_var=param, component_var=comp, mc_var=mc)

    # 5. Stress tests
    log("[5/5] Stress tests")
    out["stress_hist"] = historical_replay(prices, weights, st.get("scenarios", {}))
    out["stress_hypo"] = hypothetical_shocks(weights, st.get("shocks", {}))
    out["stress_grid"] = vol_corr_grid(pm, lvl)
    out["worst_windows"] = worst_windows(portfolio_returns(rets, weights))
    out["runtime_s"] = time.time() - t0
    log(f"Done in {out['runtime_s']:.0f}s")
    return out


def save_tables(res: dict, outdir: Path):
    outdir.mkdir(parents=True, exist_ok=True)
    res["backtest"].to_csv(outdir / "backtest_summary.csv", index=False)
    if "portfolio_backtest" in res:
        res["portfolio_backtest"].to_csv(outdir / "portfolio_backtest_summary.csv", index=False)
    res["forecasts"].to_csv(outdir / "var_es_forecasts.csv")
    res["sim_table"].to_csv(outdir / "monte_carlo_comparison.csv")
    res["component_var"].to_csv(outdir / "component_var.csv")
    res["stress_hist"].to_csv(outdir / "stress_historical.csv")
    res["stress_hypo"].to_csv(outdir / "stress_hypothetical.csv")
    res["stress_grid"].to_csv(outdir / "stress_vol_corr_grid.csv")
    pd.DataFrame(res["sim_params"]).T.to_csv(outdir / "model_parameters.csv")
