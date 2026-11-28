"""
Part B (lean Monte Carlo) of the pre-registered decomposition validation.
See 02_validation_plan.md section 3.  One JSON line per run in
results/part_b.jsonl; re-running skips runs already written.

    python run_part_b.py [--procs 4] [--runs-scale 1.0] [--out results/part_b.jsonl]
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse
import json
import multiprocessing as mp
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import designs_v3 as V  # noqa: E402  (ou, to_decimal_year)

SIGMA = 0.5
BETA = 0.025
SEC_PER_YEAR = 365.2425 * 86400.0

# cell -> (sampling, seasonality, noise, censoring, beta, mode, runs)
CELLS = {
    1: ('monthly', 'fixed', 'gauss', 'none', 0.0, 'global', 500),
    2: ('sparse4', 'fixed', 'gauss', 'none', 0.0, 'global', 500),
    3: ('storms', 'fixed', 'gauss', 'none', 0.0, 'global', 500),
    4: ('winter', 'fixed', 'gauss', 'none', 0.0, 'global', 500),
    5: ('monthly', 'evolving', 'gauss', 'none', 0.0, 'global', 500),
    6: ('monthly', 'fixed', 't3', 'none', 0.0, 'global', 500),
    7: ('monthly', 'fixed', 'outliers', 'none', 0.0, 'global', 500),
    8: ('monthly', 'fixed', 'ar06', 'none', 0.0, 'global', 500),
    9: ('monthly', 'fixed', 'gauss', 'c25', 0.0, 'global', 500),
    10: ('monthly', 'fixed', 'gauss', 'c50', 0.0, 'global', 500),
    11: ('monthly', 'fixed', 'gauss', 'dlchange', 0.0, 'global', 500),
    12: ('monthly', 'fixed', 'gauss', 'none', BETA, 'global', 500),
    13: ('monthly', 'fixed', 'gauss', 'c25', BETA, 'global', 500),
    14: ('monthly', 'fixed', 'gauss', 'c50', BETA, 'global', 500),
    15: ('monthly', 'fixed', 'gauss', 'none', 0.0, 'auto', 200),
    16: ('monthly', 'evolving', 'gauss', 'none', 0.0, 'auto', 100),
}


# ----------------------------------------------------------------------------- DGP
def _dates(year, month, day_jitter, rng):
    base = pd.Timestamp(year=year, month=month, day=15)
    return base + pd.Timedelta(days=float(rng.uniform(-day_jitter, day_jitter)))


def sample_times(kind, rng):
    ts = []
    for y in range(2000, 2020):
        if kind == 'sparse4':
            ts += [_dates(y, m, 10, rng) for m in (2, 5, 8, 11)]
            continue
        for m in range(1, 13):
            if kind == 'winter' and m in (12, 1, 2) and rng.random() >= 0.25:
                continue
            ts.append(_dates(y, m, 5, rng))
        if kind == 'storms':
            for _ in range(6):
                start = pd.Timestamp(year=y, month=1, day=1) + pd.Timedelta(days=float(rng.uniform(0, 365)))
                k = int(rng.integers(3, 7))
                ts += [start + pd.Timedelta(days=float(d)) for d in np.sort(rng.uniform(0, 3, k))]
    ts = pd.DatetimeIndex(sorted(ts))
    ts = ts[(ts >= pd.Timestamp('2000-01-01')) & (ts < pd.Timestamp('2020-01-01'))]
    return ts


def seasonal(t, kind):
    if kind == 'fixed':
        return 0.6 * np.cos(2 * np.pi * t) + 0.3 * np.sin(2 * np.pi * t) + 0.2 * np.cos(4 * np.pi * t)
    u = (t - 2000.0) / 20.0
    a = 0.5 + u                                 # 0.5x -> 1.5x
    ph = 2 * np.pi * (30.0 / 365.2425) * u      # 30-day phase shift over the record
    return a * (0.6 * np.cos(2 * np.pi * t - ph) + 0.3 * np.sin(2 * np.pi * t - ph)) \
        + 0.2 * np.cos(4 * np.pi * t)


def noise(t, kind, rng):
    n = t.size
    if kind == 'gauss':
        return SIGMA * rng.normal(size=n)
    if kind == 't3':
        return SIGMA * rng.standard_t(3, n) / np.sqrt(3)
    if kind == 'outliers':
        e = SIGMA * rng.normal(size=n)
        hit = rng.random(n) < 0.10
        return e + hit * 6 * SIGMA * rng.choice([-1.0, 1.0], n)
    if kind == 'ar06':
        tau = -(1.0 / 12.0) / np.log(0.6)
        return V.ou(t, tau, SIGMA, rng)
    raise ValueError(kind)


def censor(t, x, kind):
    if kind == 'none':
        return np.full(t.size, np.nan)
    if kind in ('c25', 'c50'):
        q = 0.25 if kind == 'c25' else 0.50
        return np.full(t.size, np.quantile(x, q))
    # DL change: second half DL = first half DL - ln 2; first-half DL solved for 25% overall
    late = t >= 2010.0
    lo, hi = x.min() - 1, x.max() + 1
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        frac = np.mean(x < np.where(late, mid - np.log(2), mid))
        lo, hi = (mid, hi) if frac < 0.25 else (lo, mid)
    d1 = 0.5 * (lo + hi)
    return np.where(late, d1 - np.log(2), d1)


def simulate(cell, run):
    samp, seas, nz, cen, beta, _, _ = CELLS[cell]
    rng = np.random.default_rng(np.random.SeedSequence([cell, run]))
    dt = sample_times(samp, rng)
    t = V.to_decimal_year(dt)
    x = beta * (t - 2010.0) + seasonal(t, seas) + noise(t, nz, rng)
    dl = censor(t, x, cen)
    cens = np.isfinite(dl) & (x < dl)
    val = np.where(cens, dl, x)
    return dt, t, val, cens


def frames(val, cens):
    ln_df = pd.DataFrame({'value': val, 'censored': cens,
                          'cen_type': np.where(cens, 'lt', 'not').astype(object)})
    conc_df = ln_df.assign(value=np.exp(val))
    return ln_df, conc_df


# ----------------------------------------------------------------------------- one run
def _trend_summary(r):
    k = SEC_PER_YEAR
    return {'p': float(r.p), 'reject': bool(r.p < 0.05), 'slope': float(r.slope_per_second) * k,
            'lo': float(r.lower_ci_per_second) * k, 'hi': float(r.upper_ci_per_second) * k}


def one_run(args):
    cell, run = args
    import MannKS
    samp, seas, nz, cen, beta, mode, _ = CELLS[cell]
    out = {'cell': cell, 'run': run, 'beta': beta}
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        try:
            dt, t, val, cens = simulate(cell, run)
            ln_df, conc_df = frames(val, cens)
            out.update(n=int(t.size), prop_censored=float(cens.mean()))
            if mode == 'auto':
                res = MannKS.decompose(conc_df, dt, seasonal='auto', n_boot_auto=99,
                                       random_state=1_000_000 * cell + run)
                out.update(mode_used=res.seasonal_mode_used, auto_p=float(res.seasonal_constancy_pvalue),
                           auto_failed=int(res.diagnostics['auto']['n_failed']))
            else:
                st = 'quarter' if samp == 'sparse4' else 'month'
                out['SK'] = _trend_summary(MannKS.seasonal_trend_test(ln_df, dt, season_type=st))
                t1 = time.perf_counter()
                res = MannKS.decompose(conc_df, dt, random_state=1_000_000 * cell + run)
                out['decompose_seconds'] = time.perf_counter() - t1
                out['K'] = int(res.n_harmonics_used)
                out['D'] = _trend_summary(MannKS.deseasonalized_trend_test(res))
                if nz == 'ar06' and run < 100:   # SK block bootstrap: first 100 runs only (cost)
                    out['SK_bb'] = _trend_summary(MannKS.seasonal_trend_test(
                        ln_df, dt, season_type=st, autocorr_method='block_bootstrap',
                        random_state=run))
                if nz == 'ar06':
                    out['D_yw'] = _trend_summary(MannKS.deseasonalized_trend_test(
                        res, autocorr_method='yue_wang'))
            out['error'] = None
        except Exception as e:  # noqa: BLE001 - a failure is a result
            out['error'] = f"{type(e).__name__}: {e}"
    out['seconds'] = time.perf_counter() - t0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--procs', type=int, default=4)
    ap.add_argument('--runs', type=int, default=None, help='runs per cell (pilot only)')
    ap.add_argument('--out', default=str(HERE / 'results' / 'part_b.jsonl'))
    a = ap.parse_args()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            d = json.loads(line)
            done.add((d['cell'], d['run']))
    jobs = [(c, r) for c, spec in CELLS.items() for r in range(a.runs or spec[-1])
            if (c, r) not in done]
    # expensive cells first, to balance the pool
    jobs.sort(key=lambda j: -(CELLS[j[0]][5] == 'auto') * 10 - (CELLS[j[0]][3] == 'c50'))
    print(f"{len(jobs)} runs to do ({len(done)} already done)", flush=True)
    t0 = time.time()
    with mp.Pool(a.procs) as pool, out.open('a') as fh:
        for i, res in enumerate(pool.imap_unordered(one_run, jobs, chunksize=1), 1):
            fh.write(json.dumps(res) + '\n')
            fh.flush()
            if i % 200 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} runs, {time.time() - t0:.0f} s", flush=True)


if __name__ == '__main__':
    main()
