"""
Synthetic designs D01-D20 and the reference fit, copied verbatim from
LukeAFullard/tspec, branch claude/hopeful-johnson-hnarah, commit 48994ac:

  validation/bench_decomp_v3.py       harm, hl_fit, real_times, design
  validation/bench_decomp_heldout.py  to_decimal_year, ou, rmse

Only changes: module-level imports and the PANEL path (this folder's
data/wq_panel), and the helper prefix B. removed.  Specification:
tspec validation/decomposition_heldout_plan_3.md section 2.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import i0
from statsmodels.nonparametric.smoothers_lowess import lowess

YEAR_DAYS = 365.2425
YD = 365.2425
PANEL = Path(__file__).resolve().parent / "data" / "wq_panel"
_REAL_TIMES = {}


def to_decimal_year(dt):
    delta = pd.to_datetime(pd.Series(dt)) - pd.Timestamp("2000-01-01")
    return 2000.0 + delta.dt.total_seconds().to_numpy() / (YEAR_DAYS * 86400.0)


def ou(t, tau_years, sd, rng):
    e = np.empty(t.size)
    e[0] = sd * rng.normal()
    for i in range(1, t.size):
        phi = np.exp(-(t[i] - t[i - 1]) / tau_years)
        e[i] = phi * e[i - 1] + sd * np.sqrt(1 - phi * phi) * rng.normal()
    return e


def rmse(a, b, m=None):
    if m is not None:
        if not np.any(m):
            return np.nan
        a, b = a[m], b[m]
    return float(np.sqrt(np.mean((a - b) ** 2)))


def harm(t):
    return np.column_stack([f(2 * np.pi * k * t) for k in range(1, 5) for f in (np.cos, np.sin)])


def hl_fit(t, y, targets, robust):
    frac = min(1.0, 3.0 / (t[-1] - t[0]))
    it = 3 if robust else 0
    H = np.column_stack([np.ones_like(t), harm(t)])
    trend = lowess(y, t, frac=frac, it=it, return_sorted=False)
    for _ in range(3):
        beta = np.linalg.lstsq(H, y - trend, rcond=None)[0]
        seas = H[:, 1:] @ beta[1:]
        trend = lowess(y - seas, t, frac=frac, it=it, return_sorted=False)
    beta = np.linalg.lstsq(H, y - trend, rcond=None)[0]
    return np.interp(targets, t, trend), harm(targets) @ beta[1:]


def real_times(site):
    if site not in _REAL_TIMES:
        d = pd.read_csv(PANEL / f"{site}_00631.csv", parse_dates=["date"])
        tt = to_decimal_year(d["date"])
        _REAL_TIMES[site] = tt[tt >= tt[-1] - 25]
    return _REAL_TIMES[site].copy()


def design(k, rng):
    t0 = 2000.0
    span = 25.0
    if k == 2:
        t = t0 + (np.arange(300) + 0.5) / 12
    elif k in (3, 20):
        t = np.sort(t0 + rng.uniform(0, span, rng.poisson(100)))
    elif k in (4, 19):
        routine = t0 + (np.arange(300) + 0.5) / 12
        ev = [t0 + yr + rng.uniform(0, 1) + rng.uniform(0, rng.uniform(2, 5) / YD, rng.integers(3, 7))
              for yr in range(25) for _ in range(6)]
        t = np.unique(np.concatenate([routine, *ev]))
        t = t[t < t0 + span]
    elif k == 5:
        m = np.arange(300)
        t = t0 + (m + 0.5) / 12
        t = t[rng.random(300) < np.where(np.isin(m % 12, [11, 0, 1]), 0.25, 1.0)]
    elif k == 7:
        t = real_times("01646580")
    elif k == 8:
        t = real_times("05465500")
    else:
        t = np.sort(t0 + rng.uniform(0, span, rng.poisson(300)))
        if k == 6:
            mid = t[0] + (t[-1] - t[0]) / 2
            t = t[(t < mid - 1.5) | (t > mid + 1.5)]
    t0, L = float(t[0]), float(t[-1] - t[0])
    u = (t - t0) / L
    trend = 0.02 * (t - t0) + 0.3 * np.sin(2 * np.pi * (t - t0) / 11)
    if k in (12, 20):
        trend = trend + 0.6 * (u >= 0.5)
    if k == 13:
        trend = trend + 0.3 * np.sin(2 * np.pi * (t - t0) / 4)
    seas = 0.6 * np.cos(2 * np.pi * t) + 0.2 * np.sin(4 * np.pi * t + 0.5)
    if k in (9, 19):
        a, ph = 0.3 + 0.6 * u, 1.0 * u
        seas = a * np.cos(2 * np.pi * t - ph) / 0.6 * 0.6 + 0.2 * a / 0.6 * np.sin(4 * np.pi * t + 0.5 - 2 * ph)
    if k == 10:
        seas = 0.9 * (np.exp(5 * np.cos(2 * np.pi * (t - 0.3))) - i0(5)) / (np.exp(5) - i0(5))
    if k == 11:
        late = u >= 0.5
        s2 = 1.5 * (0.6 * np.cos(2 * np.pi * (t - 0.25)) + 0.2 * np.sin(4 * np.pi * (t - 0.25) + 0.5))
        seas = np.where(late, s2, seas)
    sd = 0.3
    if k == 14 or k == 20:
        e = sd * rng.standard_t(3, t.size) / np.sqrt(3)
    elif k == 16:
        e = ou(t, 45 / YD, sd, rng)
    elif k == 17:
        f = 1 + 0.8 * np.cos(2 * np.pi * t)
        e = sd * f / np.mean(f) * rng.normal(size=t.size)
    else:
        e = sd * rng.normal(size=t.size)
    if k in (15, 19):
        e = e - 1.0 * (rng.random(t.size) < 0.10)
    y = trend + seas + e
    cens = np.zeros(t.size, bool)
    y_other = y.copy()
    y_tspec = y.copy()
    if k == 18:
        dl = np.quantile(y, 0.25)
        cens = y < dl
        y_tspec = np.where(cens, dl, y)
        y_other = np.where(cens, dl - np.log(2), y)  # half the DL on the concentration scale
    return t, trend, seas, y_tspec, y_other, cens
