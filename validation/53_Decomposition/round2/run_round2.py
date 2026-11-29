"""
Round-2 validation harness (01_plan.md).  Results are appended to
results/*.jsonl one line per job; re-running skips finished jobs.

    python run_round2.py [--procs 4] [--part a|b|all] [--runs N] [--real-splits N]
                         [--syn-reps N] [--outdir results]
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
sys.path.insert(0, str(HERE.parent))
import designs_v3 as V          # noqa: E402  (designs, reference fit, helpers; round 1)
import run_part_b as B1         # noqa: E402  (sampling, seasonality, round 1)

PANEL = HERE / 'data' / 'wq_panel'
SIGMA, BETA = 0.5, 0.025
SEC_PER_YEAR = 365.2425 * 86400.0

# cell -> (censoring quantile or None, AR rho or None, beta, runs)
CELLS = {
    1: (0.50, None, 0.0, 500),
    2: (0.50, None, BETA, 500),
    3: (0.40, None, 0.0, 500),
    4: (0.40, None, BETA, 500),
    5: (None, 0.60, 0.0, 500),
    6: (None, 0.45, 0.0, 500),
}


def _quiet(fn, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return fn(*a, **k)


def _with_warnings(fn, *a, **k):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        out = fn(*a, **k)
    return out, [str(w.message) for w in rec]


def _summary(r):
    k = SEC_PER_YEAR
    return {'p': float(r.p), 'reject': bool(r.p < 0.05), 'slope': float(r.slope_per_second) * k,
            'lo': float(r.lower_ci_per_second) * k, 'hi': float(r.upper_ci_per_second) * k}


# ----------------------------------------------------------------------------- Part A
def records():
    return sorted(p.stem for p in PANEL.glob('*.csv'))


def load_record(name):
    d = pd.read_csv(PANEL / f'{name}.csv', parse_dates=['date'])
    d = d.sort_values('date', kind='stable').reset_index(drop=True)
    return V.to_decimal_year(d['date']), d['value'].to_numpy(float), d['censored'].to_numpy(bool)


def _frame(v, c):
    return pd.DataFrame({'value': v, 'censored': c, 'cen_type': np.where(c, 'lt', 'not').astype(object)})


def real_job(args):
    name, split = args
    t, v, c = load_record(name)
    n = t.size
    perm = np.random.default_rng(split).permutation(n)
    ntr = int(round(0.8 * n))
    tr, te = np.sort(perm[:ntr]), np.sort(perm[ntr:])
    ttr, vtr, ctr = t[tr], v[tr], c[tr]
    score = te[(~c[te]) & (t[te] >= ttr[0]) & (t[te] <= ttr[-1])]
    y_true = np.log(v[score])
    out = {'record': name, 'split': split, 'n_train': int(ntr), 'n_scored': int(score.size),
           'prop_censored': float(c.mean())}
    y_ref = np.where(ctr, np.log(vtr) - np.log(2), np.log(vtr))
    T, S = V.hl_fit(ttr, y_ref, t[score], robust=True)
    out['REF'] = V.rmse(T + S, y_true)
    for key, kw in (('D', {}), ('L', {'n_harmonics': 4})):
        t0 = time.perf_counter()
        try:
            res = _quiet(__import__('MannKS').decompose, _frame(vtr, ctr), ttr, random_state=split, **kw)
            out[key] = V.rmse(_quiet(res.predict, t[score]), y_true)
            out[key + '_K'] = int(res.n_harmonics_used)
            out[key + '_error'] = None
        except Exception as e:  # noqa: BLE001
            out[key], out[key + '_error'] = None, f"{type(e).__name__}: {e}"
        out[key + '_s'] = time.perf_counter() - t0
    return 'real', out


def record_info_job(name):
    t, v, c = load_record(name)
    res = _quiet(__import__('MannKS').decompose, _frame(v, c), t, random_state=0)
    return 'info', {'record': name, 'n': int(t.size), 'span_years': float(t[-1] - t[0]),
                    'prop_censored': float(c.mean()),
                    'n_censored_zero_weight': int(res.diagnostics['n_censored_zero_weight']),
                    'share_zero_weights': float(res.diagnostics['share_zero_weights']),
                    'K': int(res.n_harmonics_used)}


def syn_job(args):
    k, rep = args
    rng = np.random.default_rng(1_990_000 + 1_000 * k + rep)
    t, tr, se, y_tspec, y_other, cens = V.design(k, rng)
    truth = tr + se
    out = {'design': k, 'rep': rep, 'n': int(t.size)}
    T, S = V.hl_fit(t, y_other, t, robust=True)
    out['REF'] = V.rmse(T + S, truth)
    x = _frame(y_tspec, cens) if cens.any() else y_tspec
    for key, kw in (('D', {}), ('L', {'n_harmonics': 4})):
        try:
            res = _quiet(__import__('MannKS').decompose, x, t, transform='none', random_state=rep, **kw)
            sig = (res.trend + res.seasonal)[np.argsort(res.order)]
            out[key], out[key + '_error'] = V.rmse(sig, truth), None
        except Exception as e:  # noqa: BLE001
            out[key], out[key + '_error'] = None, f"{type(e).__name__}: {e}"
    return 'syn', out


# ----------------------------------------------------------------------------- Part B
def simulate(cell, run):
    q, rho, beta, _ = CELLS[cell]
    rng = np.random.default_rng(np.random.SeedSequence([200 + cell, run]))
    dt = B1.sample_times('monthly', rng)
    t = V.to_decimal_year(dt)
    if rho is None:
        e = SIGMA * rng.normal(size=t.size)
    else:
        e = V.ou(t, -(1.0 / 12.0) / np.log(rho), SIGMA, rng)
    x = beta * (t - 2010.0) + B1.seasonal(t, 'fixed') + e
    if q is None:
        cens = np.zeros(t.size, bool)
        val = x
    else:
        dl = np.quantile(x, q)
        cens = x < dl
        val = np.where(cens, dl, x)
    return dt, val, cens


def part_b_job(args):
    cell, run = args
    import MannKS
    q, rho, beta, _ = CELLS[cell]
    out = {'cell': cell, 'run': run, 'beta': beta}
    t0 = time.perf_counter()
    try:
        dt, val, cens = simulate(cell, run)
        ln_df = _frame(val, cens)
        conc = ln_df.assign(value=np.exp(val))
        out['prop_censored'] = float(cens.mean())
        out['SK'] = _summary(_quiet(MannKS.seasonal_trend_test, ln_df, dt, season_type='month'))
        res = _quiet(MannKS.decompose, conc, dt, random_state=2_000_000 * cell + run)
        out['acf1'] = float(res.diagnostics['acf1_remainder'])
        r, msgs = _with_warnings(MannKS.deseasonalized_trend_test, res)
        out['D'] = _summary(r)
        out['guard_censoring'] = any('seasonal_trend_test' in m for m in msgs)
        out['guard_acf'] = any("use autocorr_method='block_bootstrap'" in m for m in msgs)
        if rho is not None:
            out['D_yw'] = _summary(_quiet(MannKS.deseasonalized_trend_test, res, autocorr_method='yue_wang'))
            out['D_bb'] = _summary(_quiet(MannKS.deseasonalized_trend_test, res,
                                          autocorr_method='block_bootstrap', n_bootstrap=1000,
                                          random_state=run))
            if run < 100:
                out['SK_bb'] = _summary(_quiet(MannKS.seasonal_trend_test, ln_df, dt, season_type='month',
                                               autocorr_method='block_bootstrap', random_state=run))
        out['error'] = None
    except Exception as e:  # noqa: BLE001
        out['error'] = f"{type(e).__name__}: {e}"
    out['seconds'] = time.perf_counter() - t0
    return 'b', out


# ----------------------------------------------------------------------------- driver
def _call(job):
    fn, args = job
    return fn(args)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--procs', type=int, default=4)
    ap.add_argument('--part', default='all', choices=['a', 'b', 'all'])
    ap.add_argument('--runs', type=int, default=None)
    ap.add_argument('--real-splits', type=int, default=20)
    ap.add_argument('--syn-reps', type=int, default=100)
    ap.add_argument('--outdir', default=str(HERE / 'results'))
    a = ap.parse_args()
    od = Path(a.outdir)
    od.mkdir(parents=True, exist_ok=True)
    files = {'real': od / 'part_a_real.jsonl', 'info': od / 'part_a_records.jsonl',
             'syn': od / 'part_a_synthetic.jsonl', 'b': od / 'part_b.jsonl'}

    def done(kind, keys):
        p = files[kind]
        return {tuple(json.loads(l)[k] for k in keys) for l in p.read_text().splitlines()} if p.exists() else set()

    jobs = []
    if a.part in ('a', 'all'):
        recs = records()
        di = done('info', ('record',))
        jobs += [(record_info_job, r) for r in recs if (r,) not in di]
        dr = done('real', ('record', 'split'))
        jobs += [(real_job, (r, s)) for r in recs for s in range(a.real_splits) if (r, s) not in dr]
        ds = done('syn', ('design', 'rep'))
        jobs += [(syn_job, (k, r)) for k in range(1, 21) for r in range(a.syn_reps) if (k, r) not in ds]
    if a.part in ('b', 'all'):
        db = done('b', ('cell', 'run'))
        bj = [(part_b_job, (c, r)) for c, spec in CELLS.items() for r in range(a.runs or spec[-1])
              if (c, r) not in db]
        bj.sort(key=lambda j: -(CELLS[j[1][0]][1] is not None))   # slow AR cells first
        jobs = bj + jobs
    print(f"{len(jobs)} jobs", flush=True)
    t0 = time.time()
    handles = {k: p.open('a') for k, p in files.items()}
    try:
        with mp.Pool(a.procs) as pool:
            for i, (kind, res) in enumerate(pool.imap_unordered(_call, jobs, chunksize=1), 1):
                handles[kind].write(json.dumps(res) + '\n')
                handles[kind].flush()
                if i % 200 == 0 or i == len(jobs):
                    print(f"{i}/{len(jobs)} jobs, {time.time() - t0:.0f} s", flush=True)
    finally:
        for h in handles.values():
            h.close()


if __name__ == '__main__':
    main()
