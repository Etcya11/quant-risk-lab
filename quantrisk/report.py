"""
Self-contained HTML report (charts embedded as PNG) plus standalone PNGs.
"""
from __future__ import annotations

import base64
import html
import io
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# Fixed categorical order: a model keeps its colour in every chart.
MODEL_COLORS = {
    "GBM": "#257de0", "HS": "#f47230", "EWMA": "#00b894", "GARCH-N": "#f2a600",
    "GARCH-t": "#ee7fac", "GJR-GARCH-t": "#008a17", "FHS": "#6a4ce2", "EVT": "#ec4647",
}
INK, INK2, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#b5b5b5"
LIGHT_COLORS = {"green": "#0aac23", "yellow": "#fbb315", "red": "#dc3c3d"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": NEUTRAL,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.titleweight": "bold",
    "axes.titlesize": 11, "axes.titlecolor": INK, "legend.frameon": False,
    "figure.facecolor": "white", "axes.facecolor": "white", "lines.linewidth": 1.6,
})


def _tag(res):
    return " (SYNTHETIC DATA)" if res["synthetic"] else ""


def _png(fig, path: Path | None = None) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    if path is not None:
        path.write_bytes(buf.getvalue())
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def _pct(ax, axis="y", decimals=0):
    from matplotlib.ticker import PercentFormatter
    fmt = PercentFormatter(1.0, decimals=decimals)
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


# --------------------------------- figures --------------------------------- #
def fig_backtest_panels(res, level=0.99):
    fc, r = res["forecasts"], res["returns"][res["config"]["backtest"]["target"]]
    models = list(fc.columns.get_level_values("model").unique())
    loss = -r.reindex(fc.index)
    ncol = 2
    nrow = int(np.ceil(len(models) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(12, 2.3 * nrow), sharex=True, sharey=True)
    for ax, m in zip(axes.flat, models):
        v = fc[(m, level, "VaR")]
        exc = loss > v
        ax.plot(loss.index, loss.values, color=NEUTRAL, lw=0.6, label="Realised loss")
        ax.plot(v.index, v.values, color=MODEL_COLORS.get(m, INK), lw=1.4,
                label=f"{level:.0%} VaR")
        ax.scatter(loss.index[exc], loss[exc], s=14, color=INK, zorder=3,
                   label="Exception")
        n_exp = (1 - level) * v.notna().sum()
        ax.set_title(f"{m}: {exc.sum()} exceptions (expected {n_exp:.0f})",
                     loc="left", fontsize=10)
        _pct(ax)
    for ax in axes.flat[len(models):]:
        ax.set_visible(False)
    axes.flat[0].legend(loc="upper left", fontsize=8, ncol=3)
    fig.suptitle(f"Out-of-sample 1-day {level:.0%} VaR vs realised loss{_tag(res)}",
                 x=0.01, ha="left", fontweight="bold", color=INK)
    fig.tight_layout()
    return fig


def fig_exception_bars(summary, level, title):
    s = summary[summary["level"] == level].sort_values("exceptions")
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(s) + 1.2))
    colors = [MODEL_COLORS.get(m, INK) for m in s["model"]]
    ax.barh(s["model"], s["exceptions"], color=colors, height=0.6)
    exp = s["expected"].iloc[0]
    ax.axvline(exp, color=INK, ls="--", lw=1.2)
    ax.text(exp, -0.75, f" expected {exp:.0f}", color=INK, fontsize=9, va="center")
    ax.set_ylim(-1.1, len(s) - 0.5)
    for y, (x, light) in enumerate(zip(s["exceptions"], s["traffic_light"])):
        ax.text(x + 0.3, y, f"{x}  ({light})", va="center", fontsize=9, color=INK2)
    ax.set_xlabel("Number of VaR exceptions")
    ax.set_title(title, loc="left")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(s["exceptions"].max(), exp) * 1.3)
    fig.tight_layout()
    return fig


def fig_terminal(res):
    paths = res["sim_paths"]
    fig, ax = plt.subplots(figsize=(11, 5))
    s0 = next(iter(paths.values()))[0, 0]
    allt = np.concatenate([p[-1] for p in paths.values()])
    bins = np.linspace(np.quantile(allt, 0.002), np.quantile(allt, 0.995), 60)
    for m, p in paths.items():
        ax.hist(p[-1], bins=bins, density=True, histtype="step", lw=1.8,
                color=MODEL_COLORS.get(m, INK), label=m)
    ax.axvline(s0, color=INK, ls="--", lw=1, label="Start price")
    h = res["config"]["simulation"]["horizon"]
    ax.set_title(f"{h}-day terminal price distributions by model{_tag(res)}", loc="left")
    ax.set_xlabel("Simulated terminal price")
    ax.set_ylabel("Density")
    ax.legend(ncol=4, fontsize=9)
    fig.tight_layout()
    return fig


def fig_fan(res, model="GJR-GARCH-t"):
    if model not in res["sim_paths"]:
        model = next(iter(res["sim_paths"]))
    paths = res["sim_paths"][model]
    days = np.arange(paths.shape[0])
    q = {p: np.quantile(paths, p, axis=1) for p in (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)}
    c = MODEL_COLORS.get(model, "#257de0")
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.fill_between(days, q[0.01], q[0.99], color=c, alpha=0.12, lw=0, label="1st to 99th pct")
    ax.fill_between(days, q[0.05], q[0.95], color=c, alpha=0.22, lw=0, label="5th to 95th pct")
    ax.fill_between(days, q[0.25], q[0.75], color=c, alpha=0.38, lw=0, label="25th to 75th pct")
    ax.plot(days, q[0.5], color=c, lw=2, label="Median path")
    ax.axhline(paths[0, 0], color=INK, ls="--", lw=1, label="Start price")
    ax.set_title(f"{model} scenario fan{_tag(res)}", loc="left")
    ax.set_xlabel("Trading days ahead")
    ax.set_ylabel("Simulated price")
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    return fig


def fig_component(res):
    mc1 = res["mc_var"][min(res["mc_var"])]
    es_share = (mc1["component_ES"] / mc1["summary"]["ES"]).sort_values()
    comp = res["component_var"].reindex(es_share.index)
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(comp) + 1.4))
    y = np.arange(len(comp))
    ax.barh(y + 0.19, comp["weight"], height=0.36, color="#84b9f3", label="Weight")
    ax.barh(y - 0.19, es_share, height=0.36, color="#1757ac", label="Share of 1-day ES")
    ax.set_yticks(y, comp.index)
    _pct(ax, "x")
    ax.set_title(f"Weight vs contribution to portfolio tail risk{_tag(res)}", loc="left")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def fig_corr(res):
    C = res["pm"].corr_next
    fig, ax = plt.subplots(figsize=(6.8, 5.6))
    im = ax.imshow(C.values, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(C)), [c.replace(".NS", "") for c in C.columns], rotation=45, ha="right")
    ax.set_yticks(range(len(C)), [c.replace(".NS", "") for c in C.index])
    for i in range(len(C)):
        for j in range(len(C)):
            v = C.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if v > 0.6 else INK)
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(f"DCC one-day-ahead correlation{_tag(res)}", loc="left")
    fig.tight_layout()
    return fig


def fig_price(res):
    tgt = res["config"]["backtest"]["target"]
    p = res["prices"][tgt]
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.plot(p.index, p.values, color="#257de0", lw=1.3)
    ax.set_title(f"{tgt} adjusted close{_tag(res)}", loc="left")
    for label, (a, b) in res["config"]["backtest"].get("periods", {}).items():
        ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color=GRID, alpha=0.7, lw=0)
    fig.tight_layout()
    return fig


# --------------------------------- tables ---------------------------------- #
def _fmt_table(df, pct_cols=(), dec_cols=(), int_cols=(), index=True):
    d = df.copy()
    for c in pct_cols:
        if c in d:
            d[c] = d[c].map(lambda x: "" if pd.isna(x) else f"{x:.2%}")
    for c in dec_cols:
        if c in d:
            d[c] = d[c].map(lambda x: "" if pd.isna(x) else f"{x:.3f}")
    for c in int_cols:
        if c in d:
            d[c] = d[c].map(lambda x: "" if pd.isna(x) else f"{int(x)}")
    return d.to_html(index=index, border=0, classes="tbl", escape=True)


def _light(v):
    return f'<span class="pill" style="background:{LIGHT_COLORS[v]}">{v}</span>'


def backtest_table_html(summary):
    d = summary.copy()
    cols = ["model", "level", "exceptions", "expected", "exception_rate", "kupiec_p",
            "christoffersen_ind_p", "cc_p", "traffic_light", "AS_Z2", "MF_p",
            "FZ0_loss", "FZ0_rank", "avg_VaR", "avg_ES"]
    d = d[cols]
    d["level"] = d["level"].map(lambda x: f"{x:.0%}")
    html_tbl = _fmt_table(d, pct_cols=["exception_rate", "avg_VaR", "avg_ES"],
                          dec_cols=["kupiec_p", "christoffersen_ind_p", "cc_p", "AS_Z2",
                                    "MF_p", "FZ0_loss"], index=False)
    for v in LIGHT_COLORS:
        html_tbl = html_tbl.replace(f"<td>{v}</td>", f"<td>{_light(v)}</td>")
    return html_tbl


# ------------------------------- narrative --------------------------------- #
def key_findings(res) -> list[str]:
    s = res["backtest"]
    tgt = res["config"]["backtest"]["target"]
    out = []
    s99 = s[s["level"] == 0.99]
    best = s99.sort_values("FZ0_rank").iloc[0]
    out.append(f"At 99%, <b>{best['model']}</b> has the best joint VaR/ES score "
               f"(lowest FZ0 loss) on {tgt}, with {best['exceptions']} exceptions against "
               f"{best['expected']:.0f} expected.")
    passed = s99[s99["passes_coverage"]]["model"].tolist()
    failed = s99[~s99["passes_coverage"]]["model"].tolist()
    if passed:
        out.append(f"Models passing both Kupiec and Christoffersen at 99% (5% test size): "
                   f"{', '.join(passed)}.")
    if failed:
        out.append(f"Models rejected at 99%: {', '.join(failed)}.")
    gbm = s99[s99["model"] == "GBM"]
    if len(gbm):
        g = gbm.iloc[0]
        out.append(f"The constant-volatility GBM model records {g['exceptions']} exceptions "
                   f"({g['exception_rate']:.2%} vs 1.00% target), Basel zone "
                   f"<b>{g['traffic_light']}</b>, and an Acerbi-Szekely Z2 of {g['AS_Z2']:.2f}.")
    per = res["periods"].get(0.99)
    if per is not None and len(per):
        stress_row = per.iloc[np.argmax(per.drop(columns=["days", "expected"]).max(axis=1).values)]
        worst_m = stress_row.drop(["days", "expected"]).astype(float).idxmax()
        out.append(f"Exceptions cluster in stress periods: in <i>{html.escape(stress_row.name)}</i> "
                   f"{worst_m} breached {int(stress_row[worst_m])} times over "
                   f"{int(stress_row['days'])} days (expected {stress_row['expected']}).")
    pv, mc = res["param_var"], res["mc_var"]
    h1 = mc[min(mc)]["summary"]
    out.append(f"Portfolio 1-day {res['config']['portfolio']['level']:.0%} VaR: "
               f"{pv['VaR']:.2%} delta-normal vs {h1['VaR']:.2%} filtered-HS Monte Carlo "
               f"(ES {h1['ES']:.2%}); the gap is the fat-tail premium a normal model misses.")
    return out


CSS = """
body{font-family:-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;color:#191919;
     max-width:1150px;margin:32px auto;padding:0 20px;line-height:1.5;background:#f9f9f9}
section{background:#fff;border-radius:10px;padding:22px 26px;margin:18px 0;
        box-shadow:0 1px 3px rgba(0,0,0,.06)}
h1{margin:0 0 4px;font-size:28px} h2{margin-top:0;font-size:20px}
.sub{color:#666} .banner{background:#fff4dc;border:1px solid #fbb315;border-radius:8px;
 padding:10px 14px;margin:14px 0;font-weight:600}
.tbl{border-collapse:collapse;font-size:12.5px;width:100%;margin:8px 0}
.tbl th{background:#f2f2f2;text-align:left;padding:6px 8px;font-weight:600}
.tbl td{padding:5px 8px;border-bottom:1px solid #eee}
.pill{color:#fff;border-radius:10px;padding:1px 8px;font-size:11px;font-weight:600}
img{max-width:100%;margin:8px 0} li{margin:4px 0}
.note{font-size:13px;color:#666} code{background:#f2f2f2;padding:1px 4px;border-radius:3px}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:16px}
@media(max-width:800px){.grid2{grid-template-columns:1fr}}
"""


def build_report(res: dict, outdir: Path) -> Path:
    outdir = Path(outdir)
    figdir = outdir / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    cfg = res["config"]
    tgt = cfg["backtest"]["target"]
    img = lambda fig, name: f'<img src="data:image/png;base64,{_png(fig, figdir / name)}">'

    parts = [f"<h1>Quant Risk Lab report: {html.escape(cfg['name'].upper())}</h1>",
             f'<div class="sub">Generated {datetime.now():%Y-%m-%d %H:%M} · data '
             f'{res["prices"].index[0].date()} to {res["prices"].index[-1].date()} · '
             f'{len(res["returns"]):,} daily returns · runtime {res["runtime_s"]:.0f}s</div>']
    if res["synthetic"]:
        parts.append('<div class="banner">SYNTHETIC DATA: this run uses the built-in simulated '
                     'market (GJR-GARCH-t with injected crash periods), not real prices. '
                     'Tickers are labels only. Run without <code>--synthetic</code> for real data.</div>')

    parts.append("<section><h2>Key findings</h2><ul>"
                 + "".join(f"<li>{x}</li>" for x in key_findings(res)) + "</ul></section>")

    parts.append(f"<section><h2>1. Data</h2>{img(fig_price(res), 'price.png')}"
                 '<p class="note">Shaded bands are the stress periods analysed in section 2.</p></section>')

    bt = cfg["backtest"]
    parts.append(
        f"<section><h2>2. Out-of-sample VaR/ES backtest: {html.escape(tgt)}</h2>"
        f'<p class="note">Rolling {bt["window"]}-day estimation window, parameters re-estimated '
        f'every {bt["refit_every"]} days, volatility updated daily. Each forecast uses only data '
        f'available the day before. p-values above 0.05 mean the model is not rejected.</p>'
        + backtest_table_html(res["backtest"])
        + '<div class="grid2">'
        + img(fig_exception_bars(res["backtest"], 0.99, f"99% VaR exceptions{_tag(res)}"), "exceptions_99.png")
        + img(fig_exception_bars(res["backtest"], 0.95, f"95% VaR exceptions{_tag(res)}"), "exceptions_95.png")
        + "</div>" + img(fig_backtest_panels(res, 0.99), "backtest_panels_99.png")
        + "<h3>Exceptions by market regime (99% VaR)</h3>"
        + _fmt_table(res["periods"][0.99], int_cols=["days"]) + "</section>")

    if "portfolio_backtest" in res:
        parts.append("<section><h2>3. Portfolio-level backtest</h2>"
                     '<p class="note">Same models applied to the constant-weight, daily-rebalanced '
                     "portfolio return series.</p>"
                     + backtest_table_html(res["portfolio_backtest"])
                     + img(fig_exception_bars(res["portfolio_backtest"], 0.99,
                                              f"Portfolio 99% VaR exceptions{_tag(res)}"),
                           "portfolio_exceptions_99.png") + "</section>")

    sim = cfg["simulation"]
    st = res["sim_table"].copy()
    pct_cols = [c for c in st.columns if c.startswith(("P(", "VaR", "ES", "Mean max", "95th pct max"))]
    parts.append(
        f"<section><h2>4. {sim['horizon']}-day Monte Carlo scenarios: {html.escape(sim.get('target', tgt))}</h2>"
        f'<p class="note">{sim["n_sims"]:,} paths per model, same seed. Not a forecast: a '
        "distribution of outcomes implied by each model.</p>"
        + _fmt_table(st, pct_cols=pct_cols,
                     dec_cols=[c for c in st.columns if "price" in c])
        + img(fig_terminal(res), "terminal_distributions.png")
        + img(fig_fan(res), "fan_chart.png") + "</section>")

    pm, pf = res["pm"], cfg["portfolio"]
    mc_rows = {f"{h}-day": {"VaR": v["summary"]["VaR"], "ES": v["summary"]["ES"]}
               for h, v in res["mc_var"].items()}
    mc_rows["1-day delta-normal"] = {"VaR": res["param_var"]["VaR"], "ES": res["param_var"]["ES"]}
    parts.append(
        f"<section><h2>5. Portfolio risk ({pf['level']:.0%})</h2>"
        f'<p class="note">GJR-GARCH-t per asset, DCC(1,1) correlation (a = {pm.dcc_a:.4f}, '
        f"b = {pm.dcc_b:.4f}). Monte Carlo jointly bootstraps standardised residual vectors "
        "(filtered historical simulation), which keeps the joint tails seen in the data.</p>"
        + _fmt_table(pd.DataFrame(mc_rows).T, pct_cols=["VaR", "ES"])
        + "<h3>Euler risk decomposition (delta-normal)</h3>"
        + _fmt_table(res["component_var"], pct_cols=["weight", "vol_1d", "marginal_VaR",
                                                     "component_VaR", "pct_of_VaR"])
        + '<div class="grid2">' + img(fig_component(res), "component_risk.png")
        + img(fig_corr(res), "dcc_correlation.png") + "</div></section>")

    parts.append(
        "<section><h2>6. Stress tests</h2><h3>Historical replay (current weights)</h3>"
        + _fmt_table(res["stress_hist"], pct_cols=["portfolio_return", "max_drawdown",
                                                   "worst_day", "worst_asset_return"])
        + "<h3>Worst observed windows</h3>" + _fmt_table(res["worst_windows"], pct_cols=["loss"])
        + "<h3>Hypothetical shocks</h3>" + _fmt_table(res["stress_hypo"], pct_cols=["portfolio_return"])
        + f"<h3>{pf['level']:.0%} 1-day VaR under volatility and correlation stress</h3>"
        + _fmt_table(res["stress_grid"], pct_cols=list(res["stress_grid"].columns))
        + "</section>")

    parts.append(
        "<section><h2>Method notes and limitations</h2><ul>"
        "<li>VaR and ES are reported as positive losses in log-return units for 1-day "
        "backtests and simple-return units for multi-day portfolio results.</li>"
        "<li>The Acerbi-Szekely Z2 is 0 under a correct model; values above about 0.7 "
        "indicate ES underestimation at roughly the 5% level.</li>"
        "<li>The McNeil-Frey p-value tests whether losses beyond VaR exceed the ES forecast "
        "on average (one-sided bootstrap).</li>"
        "<li>FZ0 is a strictly consistent scoring function for the (VaR, ES) pair, so its "
        "ranking is a fair comparison of models.</li>"
        "<li>Results depend on the window, refit frequency and sample. Model outputs are "
        "scenario distributions, not price predictions or investment advice.</li>"
        "</ul></section>")

    doc = (f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Quant Risk Lab: "
           f"{html.escape(cfg['name'])}</title><style>{CSS}</style></head><body>"
           + "".join(parts) + "</body></html>")
    path = outdir / "report.html"
    path.write_text(doc, encoding="utf-8")
    return path
