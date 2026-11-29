import numpy as np
import pytest


@pytest.fixture(autouse=True)
def _seed_global_numpy_rng():
    """Make tests that draw from numpy's global RNG deterministic."""
    np.random.seed(20240101)
    yield


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: long-running test (decomposition auto mode, Monte Carlo checks)")


@pytest.fixture
def lwp_ci_capture(monkeypatch):
    """
    Record the inputs of every ``_confidence_intervals`` call, so LWP-TRENDS
    parity tests can check the upper limit with and without the +1 on M2
    (MannKS >= 0.8.0 applies it; LWP-TRENDS v2502 does not).
    """
    import importlib
    st = importlib.import_module('MannKS._stats')
    # the package exports functions with the same names as these modules
    tt = importlib.import_module('MannKS.trend_test')
    stt = importlib.import_module('MannKS.seasonal_trend_test')

    calls = []
    real = st._confidence_intervals

    def spy(slopes, var_s, alpha, method='direct', total_pairs=None):
        calls.append({'slopes': np.array(slopes, dtype=float), 'var_s': float(var_s),
                      'alpha': alpha, 'method': method, 'total_pairs': total_pairs})
        return real(slopes, var_s, alpha, method=method, total_pairs=total_pairs)

    for mod in (st, tt, stt):     # _segmented imports it from _stats at call time
        monkeypatch.setattr(mod, '_confidence_intervals', spy)
    return calls


def lwp_upper_limits(call):
    """(upper limit without the +1, upper limit with the +1) by R-style interpolation."""
    from scipy.stats import norm
    v = np.sort(call['slopes'][~np.isnan(call['slopes'])])
    n = v.size
    m2 = (n + norm.ppf(1 - call['alpha'] / 2) * np.sqrt(call['var_s'])) / 2
    ranks = np.arange(1, n + 1)
    return float(np.interp(m2, ranks, v)), float(np.interp(m2 + 1, ranks, v))
