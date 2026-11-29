"""Core tests for MannKS.decompose."""
import time
import warnings

import numpy as np
import pandas as pd
import pytest

import MannKS
from MannKS import _decompose as d


def _quiet(fn, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*a, **k)


def _seasonal2(t):
    return d.harmonics(t, 2) @ np.array([0.5, 0.3, 0.2, -0.1])


# ---------------------------------------------------------------- test 1
@pytest.mark.parametrize("robust", [False, True])
def test_exact_recovery_noiseless(robust):
    rng = np.random.default_rng(1)
    t = np.sort(2000 + rng.uniform(0, 15, 180))
    trend = 0.05 * (t - 2000)
    seas = _seasonal2(t)
    res = _quiet(MannKS.decompose, trend + seas, t, transform='none', n_harmonics=2,
                 robust=robust, random_state=0)
    assert np.max(np.abs(res.trend - trend)) < 1e-6
    assert np.max(np.abs(res.seasonal - seas)) < 1e-6
    assert np.all(res.weights == 1.0)
    if robust:
        assert 'robustness skipped: residual scale is approximately zero' in res.analysis_notes


# ---------------------------------------------------------------- test 2
def test_robustness_outliers():
    ratios, zero_share = [], []
    rob_err, non_err = [], []
    for seed in range(20):
        rng = np.random.default_rng(seed)
        t = np.sort(2000 + rng.uniform(0, 15, 180))
        tt = 0.05 * (t - 2000) + 0.2 * np.sin(2 * np.pi * (t - 2000) / 7)
        sig = 0.3
        y = tt + _seasonal2(t) + rng.normal(0, sig, t.size)
        out = rng.random(t.size) < 0.10
        y[out] -= 8 * sig
        r1 = _quiet(MannKS.decompose, y, t, transform='none', n_harmonics=2, robust=True)
        r0 = _quiet(MannKS.decompose, y, t, transform='none', n_harmonics=2, robust=False)
        rob_err.append(np.sqrt(np.mean((r1.trend - tt) ** 2)))
        non_err.append(np.sqrt(np.mean((r0.trend - tt) ** 2)))
        zero_share.append((np.sum(r1.weights[out] == 0), out.sum()))
    assert np.mean(non_err) >= 3 * np.mean(rob_err)
    z = np.array(zero_share)
    assert z[:, 0].sum() / z[:, 1].sum() >= 0.95


# ---------------------------------------------------------------- test 4
def _storm_design(rng, years=15):
    t = []
    for y in range(years):
        for m in range(12):
            t.append(2000 + y + (m + 0.5) / 12 + rng.uniform(-5, 5) / 365.2425)
        for _ in range(6):
            start = 2000 + y + rng.uniform(0, 1)
            t.extend(start + np.sort(rng.uniform(0, 3, rng.integers(3, 7))) / 365.2425)
    return np.sort(np.array(t))


def test_irregular_storm_bursts():
    rng = np.random.default_rng(3)
    t = _storm_design(rng)
    tt = 0.03 * (t - 2000)
    sig = 0.3
    y = tt + _seasonal2(t) + rng.normal(0, sig, t.size)
    res = _quiet(MannKS.decompose, y, t, transform='none')
    for arr in (res.trend, res.seasonal, res.remainder, res.weights):
        assert np.all(np.isfinite(arr))
    assert np.max(np.abs(res.trend - tt)) < 4 * sig


def test_irregular_winter_sparse_reduces_K():
    rng = np.random.default_rng(4)
    t = []
    for y in range(15):
        for m in range(2, 11):  # March .. November only
            t.append(2000 + y + (m + 0.5) / 12 + rng.uniform(-5, 5) / 365.2425)
    t = np.sort(np.array(t))
    sig = 0.3
    y = 0.03 * (t - 2000) + _seasonal2(t) + rng.normal(0, sig, t.size)
    res = _quiet(MannKS.decompose, y, t, transform='none')
    assert res.K_max < 4
    assert res.n_harmonics_used <= res.K_max
    assert np.all(np.isfinite(res.trend))
    assert np.max(np.abs(res.trend - 0.03 * (t - 2000))) < 4 * sig
    assert any('Phase coverage limits' in m for m in res.warnings)
    # a single isolated winter sample must not lift the cap
    t2 = np.sort(np.append(t, 2007.03))
    y2 = 0.03 * (t2 - 2000) + _seasonal2(t2) + np.random.default_rng(5).normal(0, sig, t2.size)
    res2 = _quiet(MannKS.decompose, y2, t2, transform='none')
    assert res2.K_max == res.K_max


def test_singular_window_identical_timestamps():
    rng = np.random.default_rng(6)
    t = np.concatenate([2000 + np.arange(0, 6, 1 / 12), np.full(12, 2008.0),
                        2010 + np.arange(0, 6, 1 / 12)])
    y = 0.02 * (t - 2000) + _seasonal2(t) + rng.normal(0, 0.2, t.size)
    res = _quiet(MannKS.decompose, y, t, transform='none', n_harmonics=2)
    assert np.all(np.isfinite(res.trend))
    assert res.diagnostics['n_trend_widenings'] > 0
    assert 'tied timestamps present without aggregation' in res.analysis_notes


# ---------------------------------------------------------------- test 6
def _censored_frame(seed=0, n=200):
    rng = np.random.default_rng(seed)
    t = np.sort(2000 + rng.uniform(0, 12, n))
    y = np.exp(0.02 * (t - 2000) + _seasonal2(t) + rng.normal(0, 0.3, n))
    dl = np.quantile(y, 0.25)
    x = MannKS.prepare_censored_data([f"<{dl:.5f}" if v < dl else v for v in y])
    return x, t


def test_reproducibility_and_global_rng_untouched():
    pytest.importorskip("ndimpute")
    x, t = _censored_frame()
    state = np.random.get_state()
    a = _quiet(MannKS.decompose, x, t, n_boot=4, random_state=11)
    b = _quiet(MannKS.decompose, x, t, n_boot=4, random_state=11)
    for name in ('trend_low', 'trend_high', 'seasonal_low', 'seasonal_high',
                 'trend_simul_low', 'trend_simul_high'):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
    c = _quiet(MannKS.decompose, x, t, n_imputations=3, random_state=5)
    e = _quiet(MannKS.decompose, x, t, n_imputations=3, random_state=5)
    np.testing.assert_array_equal(c.trend_imputation_sd, e.trend_imputation_sd)
    np.testing.assert_array_equal(c.seasonal_imputation_sd, e.seasonal_imputation_sd)
    f = _quiet(MannKS.decompose, x, t, seasonal='auto', n_boot_auto=5, random_state=2)
    g = _quiet(MannKS.decompose, x, t, seasonal='auto', n_boot_auto=5, random_state=2)
    assert f.seasonal_constancy_pvalue == g.seasonal_constancy_pvalue
    after = np.random.get_state()
    assert after[0] == state[0]
    np.testing.assert_array_equal(after[1], state[1])
    assert after[2:] == state[2:]


# ---------------------------------------------------------------- predict / output
def test_predict_and_dataframe_datetime():
    rng = np.random.default_rng(8)
    t = np.sort(2000 + rng.uniform(0, 10, 150))
    dt = pd.to_datetime('2000-01-01') + pd.to_timedelta((t - 2000) * 365.2425, unit='D')
    y = np.exp(0.02 * (t - 2000) + _seasonal2(t) + rng.normal(0, 0.2, t.size))
    res = _quiet(MannKS.decompose, y, dt)
    np.testing.assert_allclose(res.predict(res.times), res.trend + res.seasonal, atol=1e-10)
    with pytest.warns(UserWarning, match='outside the data span'):
        out = res.predict(pd.to_datetime(['1990-01-01']))
    assert np.isnan(out[0])
    with pytest.raises(TypeError):
        res.predict([2005.0])
    df = res.to_dataframe()
    assert len(df) == t.size and {'trend', 'seasonal', 'remainder', 'weight'} <= set(df.columns)
    assert 1 <= res.peak_day_of_year <= 366
    assert res.seasonal_amplitude_ratio == pytest.approx(np.exp(res.seasonal_amplitude))
    x_ds, t_ds = res.deseasonalized_series()
    assert list(x_ds.columns) == ['value', 'censored', 'cen_type']
    assert isinstance(t_ds, pd.DatetimeIndex)
    r = _quiet(MannKS.trend_test, x_ds, t_ds, slope_scaling='year')
    assert np.isfinite(r.slope)


def test_order_maps_back_to_input():
    rng = np.random.default_rng(9)
    t = 2000 + rng.uniform(0, 10, 150)   # unsorted input
    y = np.exp(_seasonal2(t) + rng.normal(0, 0.2, t.size))
    y[3] = np.nan                         # dropped silently
    res = _quiet(MannKS.decompose, y, t)
    assert 3 not in res.order
    np.testing.assert_array_equal(res.times, t[res.order])
    np.testing.assert_allclose(res.values, np.log(y[res.order]))
    assert np.all(np.diff(res.t_years) >= 0)


def test_plot_returns_and_saves(tmp_path):
    rng = np.random.default_rng(10)
    t = np.sort(2000 + rng.uniform(0, 8, 120))
    y = np.exp(_seasonal2(t) + rng.normal(0, 0.2, t.size))
    res = _quiet(MannKS.decompose, y, t)
    fig, axes = res.plot()
    assert len(axes) == 5
    import matplotlib.pyplot as plt
    plt.close(fig)
    p = tmp_path / 'decomp.png'
    assert res.plot(save_path=p) is None
    assert p.exists()


# ---------------------------------------------------------------- test 9
def test_performance_global_n600():
    rng = np.random.default_rng(12)
    t = np.sort(2000 + rng.uniform(0, 20, 600))
    y = np.exp(0.03 * (t - 2000) + _seasonal2(t) + rng.normal(0, 0.3, t.size))
    _quiet(MannKS.decompose, y, t)  # warm-up
    t0 = time.perf_counter()
    _quiet(MannKS.decompose, y, t)
    elapsed = time.perf_counter() - t0
    print(f"decompose global n=600: {elapsed:.3f} s (target 0.3 s)")
    assert elapsed < 1.0


def test_plot_with_bands_time_varying_and_gap(tmp_path):
    rng = np.random.default_rng(13)
    t = np.sort(np.concatenate([2000 + rng.uniform(0, 5, 70), 2007 + rng.uniform(0, 5, 70)]))  # 2-yr gap
    y = np.exp(0.02 * (t - 2000) + _seasonal2(t) + rng.normal(0, 0.2, t.size))
    res = _quiet(MannKS.decompose, y, t, seasonal='time_varying', n_boot=3, random_state=1)
    fig, axes = res.plot()
    line = axes[1].get_lines()[-1].get_ydata()
    assert np.isnan(line).any()           # trend line is broken across the gap
    import matplotlib.pyplot as plt
    plt.close(fig)
    assert res.plot(save_path=tmp_path / 'p.png') is None


def test_plot_scales():
    rng = np.random.default_rng(14)
    t = np.sort(2000 + rng.uniform(0, 8, 120))
    y = np.exp(_seasonal2(t) + rng.normal(0, 0.2, t.size))
    res = _quiet(MannKS.decompose, y, t)
    import matplotlib.pyplot as plt
    fig, axes = res.plot()                      # original scale by default in log mode
    assert axes[1].get_yscale() == 'log'
    plt.close(fig)
    fig, axes = res.plot(scale='transformed')
    assert axes[1].get_yscale() == 'linear'
    plt.close(fig)
    r2 = _quiet(MannKS.decompose, np.log(y), t, transform='none')
    with pytest.raises(ValueError):
        r2.plot(scale='original')
    with pytest.raises(ValueError):
        res.plot(scale='invalid')


def test_scale_invariance_transform_none():
    rng = np.random.default_rng(15)
    t = np.sort(2000 + rng.uniform(0, 12, 180))
    y = 0.05 * (t - 2000) + _seasonal2(t) + rng.normal(0, 0.2, t.size)
    y[10] += 5.0
    ref = _quiet(MannKS.decompose, y, t, transform='none', random_state=0)
    for scale in (1e-12, 1e-6, 1e6):
        res = _quiet(MannKS.decompose, y * scale, t, transform='none', random_state=0)
        assert res.n_harmonics_used == ref.n_harmonics_used
        assert res.diagnostics['convergence']['robustness_skipped'] is False
        np.testing.assert_allclose(res.trend / scale, ref.trend, atol=1e-6)
        np.testing.assert_allclose(res.seasonal / scale, ref.seasonal, atol=1e-6)
        np.testing.assert_allclose(res.weights, ref.weights, atol=1e-6)


def test_acf1_remainder_noiseless_and_outlier_robust():
    # Noiseless series should not emit a spurious autocorrelation warning
    t = np.linspace(2000, 2010, 120)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        res = MannKS.decompose(np.exp(np.cos(2 * np.pi * t)), t)
    assert np.isnan(res.diagnostics['acf1_remainder'])
    assert not any('autocorrelation' in str(w.message).lower() for w in rec)

    # One rejected outlier must not mask strong AR(1) autocorrelation
    rng = np.random.default_rng(7)
    tm = np.array([2000 + y + (m + 0.5) / 12 for y in range(20) for m in range(12)])
    e = np.zeros(tm.size)
    for i in range(1, tm.size):
        e[i] = 0.65 * e[i - 1] + 0.3 * rng.normal()
    y = 0.5 * np.cos(2 * np.pi * tm) + e
    y[100] += 8.0
    r_out = _quiet(MannKS.decompose, y, tm, transform='none')
    assert r_out.weights[100] == 0.0
    assert r_out.diagnostics['acf1_remainder'] > 0.3


def test_predict_rejects_datetime_on_numeric_fit():
    rng = np.random.default_rng(16)
    t = np.sort(2000 + rng.uniform(0, 8, 120))
    y = np.exp(_seasonal2(t) + rng.normal(0, 0.2, t.size))
    res = _quiet(MannKS.decompose, y, t)
    with pytest.raises(TypeError, match='numeric'):
        res.predict(pd.to_datetime(['2004-06-15']))


def test_plot_narrow_log_axis_has_multiple_ticks():
    rng = np.random.default_rng(17)
    t = np.array([2000 + y + (m + 0.5) / 12 for y in range(12) for m in range(12)])
    y = np.exp(0.1 * (t - 2000) + 0.2 * np.cos(2 * np.pi * t) + rng.normal(0, 0.03, t.size))
    res = _quiet(MannKS.decompose, y, t)
    import matplotlib.pyplot as plt
    fig, axes = res.plot()
    fig.canvas.draw()
    ylo, yhi = axes[3].get_ylim()
    vis_ticks = [tk for tk in axes[3].get_yticks() if ylo <= tk <= yhi]
    assert len(vis_ticks) >= 3
    plt.close(fig)


def test_phase_coverage_sliding_matches_vectorized():
    rng = np.random.default_rng(18)
    t = np.sort(2000 + rng.uniform(0, 15, 250))
    phase = np.mod(t, 1.0)
    years = np.floor(t).astype(np.int64)
    uy, yid = np.unique(years, return_inverse=True)
    srt = np.argsort(phase, kind='stable')
    ph, yi = phase[srt], yid[srt]
    tol = d.PHASE_TOL
    lo_wrap, hi_wrap = ph <= tol, ph >= 1.0 - tol
    ext_ph = np.concatenate([ph[hi_wrap] - 1.0, ph, ph[lo_wrap] + 1.0])
    ext_y = np.concatenate([yi[hi_wrap], yi, yi[lo_wrap]])
    onehot = np.zeros((ext_ph.size, uy.size), dtype=np.int32)
    onehot[np.arange(ext_ph.size), ext_y] = 1
    cum = np.zeros((ext_ph.size + 1, uy.size), dtype=np.int32)
    np.cumsum(onehot, axis=0, out=cum[1:])
    vec = ((cum[np.searchsorted(ext_ph, ph + tol, side='right')]
            - cum[np.searchsorted(ext_ph, ph - tol, side='left')]) > 0).sum(axis=1)
    sld = d._distinct_years_sliding(ext_ph, ext_y, ph, tol, uy.size)
    np.testing.assert_array_equal(sld, vec)
