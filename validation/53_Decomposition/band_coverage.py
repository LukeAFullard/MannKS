"""
Do the bootstrap bands of ``decompose(..., n_boot=...)`` cover the truth?

Synthetic records with a known trend and seasonal cycle, noise SD 0.3 (1.0 is
one natural-log unit), about 12 samples a year at uneven dates.  ``rho`` is the
noise correlation at a one-month lag.  Reports, for nominal 95 % bands:

* coverage of the pointwise trend band (mean over the middle 60 % of the
  record, and at the last sample), the simultaneous trend band (whole curve
  inside) and the seasonal band;
* the mean half-width of each band, because coverage can always be bought
  with width, next to the half-width an exact band would need
  (1.96 x the actual SD of the estimate over the replicates).

    python band_coverage.py [--reps 60] [--n-boot 79] [--jobs 4] [--cells 0 1 2]
"""
import argparse
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

# trend, rho, years, sampling, extra decompose options
CELLS = [
    ('linear', 0.0, 10, 'jitter', {}),
    ('linear', 0.4, 10, 'jitter', {}),
    ('drop', 0.0, 10, 'jitter', {}),
    ('curve', 0.4, 10, 'jitter', {}),
    ('curve', 0.4, 20, 'random', {}),
    ('linear', 0.0, 10, 'gap', {}),
    ('linear', 0.0, 10, 'jitter', {'seasonal': 'time_varying'}),
    ('linear', 0.0, 10, 'jitter', {'censor': 0.25}),
]
SD = 0.3


def sample_times(rng, kind, years, per=12):
    n = years * per
    if kind == 'jitter':
        return np.sort((np.arange(n) + 0.5 + rng.uniform(-0.4, 0.4, n)) / per)
    t = np.sort(rng.uniform(0, years, n))
    return t[(t < 0.45 * years) | (t > 0.45 * years + 2)] if kind == 'gap' else t


def true_trend(kind, t, years):
    if kind == 'linear':
        return 0.1 * (t - years)
    if kind == 'curve':
        return 0.5 * np.sin(2 * np.pi * t / 11)
    return -1.5 / (1 + np.exp(-2 * (t - 0.4 * years)))      # fall, then level


def true_seasonal(t):
    return 0.7 * np.cos(2 * np.pi * (t - 0.2)) + 0.245 * np.cos(4 * np.pi * (t - 0.4))


def noise(rng, t, rho):
    e = rng.standard_normal(t.size)
    x = e.copy()
    if rho > 0:
        r = rho ** (12 * np.diff(t))
        for i in range(1, t.size):
            x[i] = r[i - 1] * x[i - 1] + np.sqrt(1 - r[i - 1] ** 2) * e[i]
    return SD * x


def one(args):
    cell, i, n_boot = args
    import pandas as pd
    import MannKS
    kind, rho, years, sampling, opts = CELLS[cell]
    opts = dict(opts)
    cens_share = opts.pop('censor', 0.0)
    rng = np.random.default_rng([53, i])
    t = sample_times(rng, sampling, years)
    m, s = true_trend(kind, t, years), true_seasonal(t)
    y = m + s + noise(rng, t, rho)
    x = y
    if cens_share:
        dl = np.quantile(y, cens_share)
        c = y < dl
        x = pd.DataFrame({'value': np.where(c, dl, y), 'censored': c,
                          'cen_type': np.where(c, 'lt', 'not')})
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        r = MannKS.decompose(x, t + 2000, transform='none', n_harmonics=2, n_boot=n_boot,
                             random_state=i, **opts)
    mid = (t > 0.2 * years) & (t < 0.8 * years)
    in_t = (r.trend_low <= m) & (m <= r.trend_high)
    in_s = (r.seasonal_low <= s) & (s <= r.seasonal_high)
    simul = np.all((r.trend_simul_low <= m) & (m <= r.trend_simul_high))
    grid = np.linspace(0.2, 0.8, 13) * years
    return np.concatenate([
        [in_t[mid].mean(), in_t[-1], simul, in_s.mean(),
         ((r.trend_high - r.trend_low) / 2)[mid].mean(), (r.trend_high - r.trend_low)[-1] / 2,
         ((r.trend_simul_high - r.trend_simul_low) / 2)[mid].mean(),
         ((r.seasonal_high - r.seasonal_low) / 2).mean(), r.trend[-1] - m[-1]],
        np.interp(grid, t, r.trend - m)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--reps', type=int, default=60)
    ap.add_argument('--n-boot', type=int, default=79)
    ap.add_argument('--jobs', type=int, default=4)
    ap.add_argument('--cells', type=int, nargs='*', default=list(range(len(CELLS))))
    a = ap.parse_args()
    jobs = [(c, i, a.n_boot) for c in a.cells for i in range(a.reps)]
    with ProcessPoolExecutor(a.jobs) as ex:
        out = np.array(list(ex.map(one, jobs))).reshape(len(a.cells), a.reps, -1)
    print('| Trend, rho, years, sampling | Trend mid | Trend end | Trend simult. | Seasonal | '
          'Half-width mid (needed) | end (needed) | simult. | seasonal |')
    print('|---|---|---|---|---|---|---|---|---|')
    for c, o in zip(a.cells, out):
        v = o.mean(axis=0)
        need_mid, need_end = 1.96 * o[:, 9:].std(axis=0).mean(), 1.96 * o[:, 8].std()
        print(f"| {', '.join(str(q) for q in CELLS[c] if q != {})} | {v[0]:.2f} | {v[1]:.2f} | "
              f"{v[2]:.2f} | {v[3]:.2f} | {v[4]:.2f} ({need_mid:.2f}) | {v[5]:.2f} "
              f"({need_end:.2f}) | {v[6]:.2f} | {v[7]:.2f} |")


if __name__ == '__main__':
    main()
