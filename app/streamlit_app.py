"""
Quant Risk Lab dashboard.

    streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import altair as alt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from quantrisk.pipeline import load_config, run_all  # noqa: E402
from quantrisk.report import MODEL_COLORS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
st.set_page_config(page_title="Quant Risk Lab", layout="wide")

# ------------------------------- sidebar ----------------------------------- #
st.sidebar.title("Quant Risk Lab")
preset = st.sidebar.selectbox("Preset", ["nifty", "us"])
cfg = load_config(ROOT / "configs" / f"{preset}.yaml")

source = st.sidebar.radio("Data", ["Yahoo Finance", "Synthetic (offline)"])
cfg["data"]["start"] = str(st.sidebar.date_input("Start date", pd.Timestamp(cfg["data"]["start"])))
cfg["backtest"]["target"] = st.sidebar.text_input("Backtest target", cfg["backtest"]["target"])

w_text = st.sidebar.text_area(
    "Portfolio weights (ticker: weight)",
    "\n".join(f"{k}: {v}" for k, v in cfg["portfolio"]["weights"].items()), height=170)
try:
    cfg["portfolio"]["weights"] = {
        line.split(":")[0].strip(): float(line.split(":")[1])
        for line in w_text.strip().splitlines() if ":" in line}
except ValueError:
    st.sidebar.error("Weights must look like  TICKER: 0.2")
    st.stop()

all_models = ["GBM", "HS", "EWMA", "GARCH-N", "GARCH-t", "GJR-GARCH-t", "FHS", "EVT"]
cfg["backtest"]["models"] = st.sidebar.multiselect("Backtest models", all_models, all_models)
cfg["backtest"]["window"] = st.sidebar.slider("Estimation window (days)", 500, 1500, 1000, 50)
cfg["backtest"]["refit_every"] = st.sidebar.select_slider("Refit every (days)", [5, 21, 63], 21)
cfg["backtest"]["include_portfolio"] = st.sidebar.checkbox("Backtest portfolio too", False)
cfg["simulation"]["n_sims"] = st.sidebar.select_slider("Monte Carlo paths", [2000, 5000, 10000], 5000)
cfg["portfolio"]["n_sims"] = 10000
level = st.sidebar.radio("VaR level shown", [0.99, 0.95], horizontal=True)
go = st.sidebar.button("Run analysis", type="primary")


@st.cache_data(show_spinner=False)
def _run(cfg_items: str, synthetic: bool):
    import json
    return run_all(json.loads(cfg_items), synthetic=synthetic, verbose=False)


if not go and "res" not in st.session_state:
    st.title("Quant Risk Lab")
    st.write("Pick a preset and settings in the sidebar, then press **Run analysis**. "
             "A full run takes about a minute.")
    st.stop()

if go:
    import json
    with st.spinner("Fitting models and running the rolling backtest..."):
        try:
            st.session_state.res = _run(json.dumps(cfg, default=str),
                                        source.startswith("Synthetic"))
        except Exception as e:  # network errors, bad tickers
            st.error(f"Run failed: {e}")
            st.stop()

res = st.session_state.res
tgt = res["config"]["backtest"]["target"]
st.title(f"Quant Risk Lab: {tgt}")
if res["synthetic"]:
    st.warning("Synthetic data: results come from the built-in simulated market, not real prices.")

color_scale = alt.Scale(domain=list(MODEL_COLORS), range=list(MODEL_COLORS.values()))
tab_bt, tab_mc, tab_pf, tab_st = st.tabs(["Backtest", "Monte Carlo", "Portfolio", "Stress"])

# ------------------------------- backtest ---------------------------------- #
with tab_bt:
    s = res["backtest"]
    s_l = s[s["level"] == level]
    best = s_l.sort_values("FZ0_rank").iloc[0]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Best model (FZ0)", best["model"])
    c2.metric("Its exceptions", f"{best['exceptions']}", f"expected {best['expected']:.0f}",
              delta_color="off")
    c3.metric("Models passing coverage", f"{int(s_l['passes_coverage'].sum())} / {len(s_l)}")
    c4.metric("Test days", f"{int(s_l['days'].iloc[0]):,}")

    st.dataframe(
        s_l[["model", "exceptions", "expected", "kupiec_p", "christoffersen_ind_p", "cc_p",
             "traffic_light", "AS_Z2", "MF_p", "FZ0_loss", "FZ0_rank"]]
        .style.format({"kupiec_p": "{:.3f}", "christoffersen_ind_p": "{:.3f}", "cc_p": "{:.3f}",
                       "AS_Z2": "{:.2f}", "MF_p": "{:.3f}", "FZ0_loss": "{:.4f}"}),
        hide_index=True, width="stretch")

    fc = res["forecasts"]
    models = list(fc.columns.get_level_values("model").unique())
    pick = st.multiselect("Models on chart", models, [m for m in ["GBM", "GJR-GARCH-t", "EVT"] if m in models])
    loss = -res["returns"][tgt].reindex(fc.index)
    long = pd.concat([fc[(m, level, "VaR")].rename(m) for m in pick], axis=1)
    long = long.reset_index(names="date").melt("date", var_name="model", value_name="VaR")
    base = pd.DataFrame({"date": loss.index, "loss": loss.values})
    hover = alt.selection_point(fields=["date"], nearest=True, on="mouseover", empty=False)
    loss_ch = alt.Chart(base).mark_line(color="#b5b5b5", strokeWidth=0.7).encode(
        x="date:T", y=alt.Y("loss:Q", axis=alt.Axis(format="%"), title="1-day loss"))
    var_ch = alt.Chart(long).mark_line(strokeWidth=1.6).encode(
        x="date:T", y="VaR:Q", color=alt.Color("model:N", scale=color_scale),
        tooltip=["date:T", "model:N", alt.Tooltip("VaR:Q", format=".2%")])
    st.altair_chart((loss_ch + var_ch).properties(height=380).interactive(),
                    width="stretch")

    st.subheader("Exceptions by regime")
    st.dataframe(res["periods"][level], width="stretch")

    if "portfolio_backtest" in res:
        st.subheader("Portfolio-level backtest")
        pb = res["portfolio_backtest"]
        st.dataframe(pb[pb["level"] == level], hide_index=True, width="stretch")

# ------------------------------ Monte Carlo -------------------------------- #
with tab_mc:
    st.dataframe(res["sim_table"].style.format("{:,.4f}"), width="stretch")
    paths = res["sim_paths"]
    term = pd.concat([pd.DataFrame({"model": m, "price": p[-1]}) for m, p in paths.items()])
    hist = alt.Chart(term).transform_density(
        "price", groupby=["model"], as_=["price", "density"]).mark_line(strokeWidth=2).encode(
        x=alt.X("price:Q", title="Terminal price"), y="density:Q",
        color=alt.Color("model:N", scale=color_scale),
        tooltip=["model:N", alt.Tooltip("price:Q", format=",.0f")])
    st.altair_chart(hist.properties(height=360, title="Terminal price densities"),
                    width="stretch")
    m = st.selectbox("Fan chart model", list(paths), index=min(3, len(paths) - 1))
    p = paths[m]
    fan = pd.DataFrame({"day": np.arange(p.shape[0]),
                        **{f"q{int(q*100)}": np.quantile(p, q, axis=1) for q in (0.05, 0.25, 0.5, 0.75, 0.95)}})
    col = MODEL_COLORS.get(m, "#257de0")
    band1 = alt.Chart(fan).mark_area(opacity=0.2, color=col).encode(x="day:Q", y="q5:Q", y2="q95:Q")
    band2 = alt.Chart(fan).mark_area(opacity=0.4, color=col).encode(x="day:Q", y="q25:Q", y2="q75:Q")
    med = alt.Chart(fan).mark_line(color=col, strokeWidth=2).encode(
        x=alt.X("day:Q", title="Trading days ahead"), y=alt.Y("q50:Q", title="Price"),
        tooltip=["day", alt.Tooltip("q5:Q", format=",.0f"), alt.Tooltip("q50:Q", format=",.0f"),
                 alt.Tooltip("q95:Q", format=",.0f")])
    st.altair_chart((band1 + band2 + med).properties(height=360, title=f"{m}: 5-25-50-75-95th percentiles"),
                    width="stretch")

# ------------------------------- portfolio --------------------------------- #
with tab_pf:
    pv, mc = res["param_var"], res["mc_var"]
    lv = res["config"]["portfolio"]["level"]
    cols = st.columns(len(mc) + 1)
    cols[0].metric(f"1-day {lv:.0%} VaR (delta-normal)", f"{pv['VaR']:.2%}")
    for c, (h, v) in zip(cols[1:], mc.items()):
        c.metric(f"{h}-day {lv:.0%} VaR / ES (FHS MC)",
                 f"{v['summary']['VaR']:.2%}", f"ES {v['summary']['ES']:.2%}", delta_color="off")
    comp = res["component_var"].copy()
    es1 = mc[min(mc)]
    comp["share_of_ES"] = es1["component_ES"] / es1["summary"]["ES"]
    st.dataframe(comp.style.format("{:.2%}"), width="stretch")
    cl = comp.reset_index(names="asset").melt("asset", ["weight", "share_of_ES"])
    st.altair_chart(alt.Chart(cl).mark_bar().encode(
        y=alt.Y("asset:N", sort="-x"), x=alt.X("value:Q", axis=alt.Axis(format="%")),
        yOffset="variable:N",
        color=alt.Color("variable:N", scale=alt.Scale(range=["#84b9f3", "#1757ac"])),
        tooltip=["asset", "variable", alt.Tooltip("value:Q", format=".1%")]
    ).properties(height=320, title="Weight vs share of tail risk"), width="stretch")
    pm = res["pm"]
    st.caption(f"DCC(1,1): a = {pm.dcc_a:.4f}, b = {pm.dcc_b:.4f}")
    C = pm.corr_next.reset_index(names="a").melt("a", var_name="b", value_name="rho")
    st.altair_chart(alt.Chart(C).mark_rect().encode(
        x="b:N", y="a:N", color=alt.Color("rho:Q", scale=alt.Scale(scheme="blues", domain=[0, 1])),
        tooltip=["a", "b", alt.Tooltip("rho:Q", format=".2f")]).properties(
        height=360, title="DCC correlation forecast"), width="stretch")

# -------------------------------- stress ----------------------------------- #
with tab_st:
    st.subheader("Historical replay")
    st.dataframe(res["stress_hist"], width="stretch")
    st.subheader("Worst observed windows")
    st.dataframe(res["worst_windows"], width="stretch")
    st.subheader("Hypothetical shocks")
    st.dataframe(res["stress_hypo"], width="stretch")
    st.subheader(f"{lv:.0%} VaR under vol x correlation stress")
    st.dataframe(res["stress_grid"].style.format("{:.2%}").background_gradient(cmap="Oranges"),
                 width="stretch")
