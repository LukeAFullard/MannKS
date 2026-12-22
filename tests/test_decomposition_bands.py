"""Bootstrap bands of decompose(): residual correction and small-sample factor."""
import warnings

import numpy as np
import pytest

import MannKS
from MannKS import _decompose as d


def _times(rng, kind='jitter', years=12, per=8):
    n = years * per
    t = np.sort((np.arange(n) + 0.5 + rng.uniform(-0.4, 0.4, n)) / per)
    if kind == 'gap':
        t = t[(t < 5) | (t > 7)]
    return t + 2000.0


def _boot(y, t, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return MannKS.decompose(y, t, transform='none', n_harmonics=2, **kw)


@pytest.mark.parametrize('kind', ['jitter', 'gap'])
@pytest.mark.parametrize('mode', ['global', 'time_varying'])
def test_residual_adjoint_matches_dense_matrix(kind, mode):
    rng = np.random.default_rng(0)
    t = _times(rng, kind)
    n = t.size
    w = rng.uniform(0, 1, n)
    w[::9] = 0.0
    sm = d.GlobalSeasonal(t, 2) if mode == 'global' else d.TimeVaryingSeasonal(t, w, 2, 3.5)
    Q = np.empty((n, n))
    for j in range(n):
        e = np.eye(n)[j]
        r = d.backfit(t, e, w, sm, 1.5, tol=1e-12, max_iter=400)
        Q[:, j] = e - r['trend'] - r['seasonal']
    V = rng.standard_normal((n, 4))
    got = d._residual_adjoint(t, w, sm, 1.5, V, tol=1e-12, max_iter=400)
    np.testing.assert_allclose(got, Q.T @ V, atol=1e-9)


def test_smoother_adjoint_same_without_cache(monkeypatch):
    rng = np.random.default_rng(1)
    t = _times(rng)
    w, V = np.ones(t.size), rng.standard_normal((t.size, 3))
    sm = d.GlobalSeasonal(t, 2)
    a = d._residual_adjoint(t, w, sm, 1.5, V)
    monkeypatch.setattr(d, '_CACHE_NNZ', 0)
    np.testing.assert_allclose(d._residual_adjoint(t, w, sm, 1.5, V), a, rtol=1e-12)


def test_correction_restores_year_to_year_variation():
    """Yearly means of the residuals regain the spread of those of the errors."""
    raw, fixed, true = [], [], []
    for i in range(40):
        rng = np.random.default_rng([2, i])
        t = _times(rng, years=10, per=12)
        e = rng.standard_normal(t.size)
        w = np.ones(t.size)
        sm = d.GlobalSeasonal(t, 2)
        f = d.backfit(t, e, w, sm, 1.5)
        r = e - f['trend'] - f['seasonal']
        add = d.residual_correction(t, r, w, sm, 1.5, 1)
        blk = d._block_index(t, 1)
        for v, out in ((e, true), (r, raw), (r + add, fixed)):
            out.append(np.mean([v[blk == b].mean() ** 2 for b in range(blk.max() + 1)]))
    raw, fixed, true = (np.sqrt(np.mean(v)) for v in (raw, fixed, true))
    assert raw < 0.7 * true                      # the problem
    assert 0.8 * true < fixed < 1.15 * true      # the fix


def test_zero_weight_outlier_does_not_leak_into_its_block():
    rng = np.random.default_rng(3)
    t = _times(rng, years=10, per=12)
    r = rng.standard_normal(t.size)
    w = np.ones(t.size)
    w[60] = 0.0
    sm = d.GlobalSeasonal(t, 2)
    a = d.residual_correction(t, r, w, sm, 1.5, 1)
    r[60] = 1e6
    np.testing.assert_allclose(d.residual_correction(t, r, w, sm, 1.5, 1), a)


def test_bands_centred_scale_equivariant_and_nested():
    rng = np.random.default_rng(4)
    t = _times(rng, years=10, per=12)
    y = np.cos(2 * np.pi * t) + 0.3 * rng.standard_normal(t.size)
    a = _boot(y, t, n_boot=20, random_state=1)
    b = _boot(1000 * y + 5, t, n_boot=20, random_state=1)
    np.testing.assert_allclose((a.trend_low + a.trend_high) / 2, a.trend, atol=1e-10)
    np.testing.assert_allclose((a.seasonal_low + a.seasonal_high) / 2, a.seasonal, atol=1e-10)
    np.testing.assert_allclose(b.trend_low, 1000 * a.trend_low + 5, rtol=1e-5)
    assert np.all(a.trend_simul_low <= a.trend_low + 1e-12)
    assert np.all(a.trend_simul_high >= a.trend_high - 1e-12)
    bs = a.diagnostics['bootstrap']
    assert bs['n_source_blocks'] in (9, 10) and bs['pointwise_multiplier'] > 2.2


def test_few_blocks_warns():
    rng = np.random.default_rng(5)
    t = _times(rng, years=7, per=12)
    res = _boot(0.3 * rng.standard_normal(t.size), t, n_boot=3, block_years=3, random_state=1)
    assert any('rest on only 2 blocks' in m for m in res.warnings)


def test_bands_cover_a_known_trend():
    """Pointwise coverage was about 0.75 before the correction."""
    hit = []
    for i in range(16):
        rng = np.random.default_rng([6, i])
        t = _times(rng, years=10, per=12)
        m = 0.1 * (t - 2010)
        y = m + 0.7 * np.cos(2 * np.pi * t) + 0.3 * rng.standard_normal(t.size)
        r = _boot(y, t, n_boot=30, random_state=i)
        hit.append(np.mean((r.trend_low <= m) & (m <= r.trend_high)))
    assert np.mean(hit) > 0.85
