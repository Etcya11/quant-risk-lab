import numpy as np
import pandas as pd
import pytest
from scipy import integrate, stats

from quantrisk.backtest import (acerbi_szekely_z2, christoffersen, fz0_loss,
                                kupiec_pof, mcneil_frey, rolling_forecasts,
                                backtest_summary, traffic_light)
from quantrisk.data import log_returns, synthetic_prices
from quantrisk.garch import fit_garch, next_variance, variance_filter
from quantrisk.innovations import (EmpiricalInnovation, EVTInnovation,
                                   NormalInnovation, StudentTInnovation)
from quantrisk.models import GarchModel, model_zoo, stationary_bootstrap
from quantrisk.portfolio import PortfolioModel
from quantrisk.stress import stressed_cov


def simulate_gjr(n=3000, mu=3e-4, omega=2e-6, alpha=0.04, gamma=0.10, beta=0.88, nu=6, seed=1):
    rng = np.random.default_rng(seed)
    h = omega / (1 - alpha - gamma / 2 - beta)
    e_prev, r = 0.0, np.empty(n)
    for t in range(n):
        if t:
            h = omega + (alpha + gamma * (e_prev < 0)) * e_prev ** 2 + beta * h
        e_prev = np.sqrt(h) * rng.standard_t(nu) * np.sqrt((nu - 2) / nu)
        r[t] = mu + e_prev
    return r


@pytest.fixture(scope="module")
def gjr_returns():
    return simulate_gjr()


# ------------------------------- GARCH ------------------------------------- #
def test_variance_filter_matches_python_loop():
    rng = np.random.default_rng(0)
    eps = rng.standard_normal(500) * 0.01
    om, a, g, b, h0 = 1e-6, 0.05, 0.08, 0.88, 1e-4
    h = variance_filter(eps, om, a, g, b, h0)
    ref = np.empty(500)
    ref[0] = h0
    for t in range(1, 500):
        ref[t] = om + (a + g * (eps[t - 1] < 0)) * eps[t - 1] ** 2 + b * ref[t - 1]
    np.testing.assert_allclose(h, ref, rtol=1e-10)


def test_next_variance_uses_last_shock():
    # The bug fixed from the original script: the forecast must react to eps[T].
    h_calm = next_variance(0.0, 1e-4, 1e-6, 0.05, 0.0, 0.9)
    h_shock = next_variance(-0.05, 1e-4, 1e-6, 0.05, 0.0, 0.9)
    assert h_shock > h_calm
    assert h_shock == pytest.approx(1e-6 + 0.05 * 0.0025 + 0.9 * 1e-4)


def test_gjr_recovers_true_parameters(gjr_returns):
    f = fit_garch(gjr_returns, dist="t", asym=True)
    assert f.alpha == pytest.approx(0.04, abs=0.03)
    assert f.gamma == pytest.approx(0.10, abs=0.05)
    assert f.beta == pytest.approx(0.88, abs=0.04)
    assert f.nu == pytest.approx(6, abs=2.5)
    assert f.persistence < 1


def test_matches_arch_library(gjr_returns):
    arch = pytest.importorskip("arch")
    ours = fit_garch(gjr_returns, dist="t", asym=True)
    ref = arch.arch_model(gjr_returns * 100, vol="GARCH", p=1, o=1, q=1,
                          dist="t").fit(disp="off").params
    assert ours.alpha == pytest.approx(ref["alpha[1]"], abs=0.01)
    assert ours.gamma == pytest.approx(ref["gamma[1]"], abs=0.01)
    assert ours.beta == pytest.approx(ref["beta[1]"], abs=0.01)
    assert ours.nu == pytest.approx(ref["nu"], abs=0.3)


# ----------------------------- innovations --------------------------------- #
@pytest.mark.parametrize("nu", [4, 6, 15])
def test_student_t_es_matches_numerical_integral(nu):
    d = StudentTInnovation(nu)
    level = 0.99
    q = d.loss_quantile(level)
    s = d.scale
    pdf = lambda x: stats.t.pdf(x / s, nu) / s  # density of the scaled loss
    num, _ = integrate.quad(lambda x: x * pdf(x), q, np.inf)
    assert d.loss_es(level) == pytest.approx(num / (1 - level), rel=1e-4)
    # unit variance
    assert np.var(d.sample(400_000, np.random.default_rng(0))) == pytest.approx(1, rel=0.03)


def test_normal_var_es_known_values():
    d = NormalInnovation()
    assert d.loss_quantile(0.99) == pytest.approx(2.3263, abs=1e-4)
    assert d.loss_es(0.99) == pytest.approx(2.6652, abs=1e-4)


def test_evt_tail_close_to_true_t_tail():
    z = StudentTInnovation(4).sample(20_000, np.random.default_rng(3))
    evt = EVTInnovation(z)
    true = StudentTInnovation(4)
    assert evt.xi > 0  # heavy tail detected
    for lv in (0.99, 0.995):
        assert evt.loss_quantile(lv) == pytest.approx(true.loss_quantile(lv), rel=0.12)
        assert evt.loss_es(lv) == pytest.approx(true.loss_es(lv), rel=0.15)


def test_empirical_innovation_standardised():
    e = EmpiricalInnovation(np.random.default_rng(0).standard_normal(1000) * 3 + 2)
    assert e.z.mean() == pytest.approx(0, abs=1e-12)
    assert e.z.std(ddof=1) == pytest.approx(1)


# ---------------------------- coverage tests ------------------------------- #
def test_kupiec_perfect_rate_not_rejected():
    exc = np.zeros(1000, bool)
    exc[::100] = True  # exactly 1%
    lr, p = kupiec_pof(exc, 0.99)
    assert lr == pytest.approx(0, abs=1e-9) and p == pytest.approx(1)


def test_kupiec_known_value():
    exc = np.zeros(250, bool)
    exc[:8] = True
    lr, _ = kupiec_pof(exc, 0.99)
    # closed form: -2[(242)ln .99 + 8 ln .01 - 242 ln(242/250) - 8 ln(8/250)]
    ref = -2 * (242 * np.log(.99) + 8 * np.log(.01) - 242 * np.log(242 / 250) - 8 * np.log(8 / 250))
    assert lr == pytest.approx(ref)


def test_christoffersen_detects_clustering():
    spread = np.zeros(1000, bool)
    spread[::100] = True
    clustered = np.zeros(1000, bool)
    clustered[500:510] = True
    assert christoffersen(spread, 0.99)[1] > 0.5
    assert christoffersen(clustered, 0.99)[1] < 0.001


def test_traffic_light_basel_zones():
    def zone(x):
        e = np.zeros(250, bool)
        e[:x] = True
        return traffic_light(e, 0.99)
    assert [zone(4), zone(5), zone(9), zone(10)] == ["green", "yellow", "yellow", "red"]


def test_es_tests_under_correct_model():
    rng = np.random.default_rng(0)
    n, lv = 100_000, 0.975
    L = rng.standard_normal(n)
    v = np.full(n, NormalInnovation().loss_quantile(lv))
    e = np.full(n, NormalInnovation().loss_es(lv))
    assert abs(acerbi_szekely_z2(L, v, e, lv)) < 0.05
    mean, p, k = mcneil_frey(L, v, e)
    assert abs(mean) < 0.02 and p > 0.05
    # a model with ES 30% too low must be flagged
    assert acerbi_szekely_z2(L, v, e * 0.7, lv) > 0.3


def test_fz0_prefers_true_forecast():
    rng = np.random.default_rng(1)
    y = rng.standard_normal(200_000)
    d, lv = NormalInnovation(), 0.99
    good = fz0_loss(y, d.loss_quantile(lv), d.loss_es(lv), lv).mean()
    bad = fz0_loss(y, 0.7 * d.loss_quantile(lv), 0.7 * d.loss_es(lv), lv).mean()
    assert good < bad


# ------------------------------- models ------------------------------------ #
def test_all_models_fit_forecast_simulate(gjr_returns):
    r = gjr_returns[:1200]
    rng = np.random.default_rng(0)
    for name, m in model_zoo().items():
        m.fit(r)
        fc = m.forecast(r, (0.95, 0.99))
        assert 0 < fc[0.95][0] < fc[0.99][0], name
        assert fc[0.99][1] >= fc[0.99][0], name  # ES >= VaR
        sims = m.simulate(r, 20, 500, rng)
        assert sims.shape == (20, 500) and np.isfinite(sims).all(), name


def test_stationary_bootstrap_keeps_blocks():
    data = np.arange(1000.0)
    s = stationary_bootstrap(data, 50, 200, mean_block=20, rng=np.random.default_rng(0))
    consecutive = np.mean(np.diff(s, axis=0) == 1)
    assert consecutive > 0.9  # most steps continue the block
    iid = stationary_bootstrap(data, 50, 200, mean_block=1, rng=np.random.default_rng(0))
    assert np.mean(np.diff(iid, axis=0) == 1) < 0.01


def test_backtest_correct_model_passes(gjr_returns):
    r = pd.Series(gjr_returns, index=pd.bdate_range("2010-01-01", periods=len(gjr_returns)))
    fc = rolling_forecasts(r, {"GJR-GARCH-t": GarchModel("t", True)}, window=1000,
                           refit_every=63, levels=(0.95, 0.99), verbose=False)
    s = backtest_summary(fc, r)
    assert (s["kupiec_p"] > 0.01).all()
    # no look-ahead: first forecast date is the day after the first window
    assert fc.index[0] == r.index[1000]


# ------------------------------ portfolio ---------------------------------- #
@pytest.fixture(scope="module")
def port():
    tk = ["IDX", "A", "B", "C", "D"]
    rets = log_returns(synthetic_prices(tk, start="2016-01-01", end="2021-12-31"))
    return PortfolioModel.fit(rets, {"A": 0.4, "B": 0.3, "C": 0.2, "D": 0.1}, window=1000)


def test_component_var_sums_to_total(port):
    tot, table = port.parametric_var(0.99)
    assert table["component_VaR"].sum() == pytest.approx(tot["VaR"])
    assert table["pct_of_VaR"].sum() == pytest.approx(1.0)


def test_component_es_sums_to_total(port):
    res, comp, _ = port.monte_carlo_var(1, 0.99, n_sims=20_000)
    assert comp.sum() == pytest.approx(res["ES"], rel=1e-9)
    assert res["ES"] >= res["VaR"]


def test_dcc_valid(port):
    assert 0 <= port.dcc_a and 0 <= port.dcc_b and port.dcc_a + port.dcc_b < 1
    R = port.R_next
    np.testing.assert_allclose(np.diag(R), 1)
    assert np.all(np.linalg.eigvalsh(R) > 0)


def test_stress_raises_var(port):
    base = port.parametric_var(0.99)[0]["VaR"]
    stressed = port.parametric_var(0.99, stressed_cov(port.cov_next, 2.0, 0.5))[0]["VaR"]
    assert stressed > 2 * base
