"""
Part A (decomposition accuracy vs the brief v2 section 8 reference) of the
pre-registered decomposition validation.  See 02_validation_plan.md section 2.

    python run_part_a.py [--procs 4] [--real-splits 20] [--syn-reps 100]

Writes results/part_a_real.jsonl and results/part_a_synthetic.jsonl (one line
per split / replicate); re-running skips work already written.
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
import designs_v3 as V  # noqa: E402

RECORDS = sorted(p.stem for p in (HERE / 'data' / 'wq_panel').glob('*.csv'))


def _quiet_decompose(*a, **k):
    import MannKS
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return MannKS.decompose(*a, **k)


def load_record(name):
    d = pd.read_csv(HERE / 'data' / 'wq_panel' / f'{name}.csv', parse_dates=['date'])
    d = d.sort_values('date', kind='stable').reset_index(drop=True)
    t = V.to_decimal_year(d['date'])
    return t, d['value'].to_numpy(float), d['censored'].to_numpy(bool)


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
    # REF: brief section 8, non-detects at ln(DL) - ln 2 (reference only)
    t0 = time.perf_counter()
    y_ref = np.where(ctr, np.log(vtr) - np.log(2), np.log(vtr))
    T, S = V.hl_fit(ttr, y_ref, t[score], robust=True)
    out['REF'] = V.rmse(T + S, y_true)
    out['REF_s'] = time.perf_counter() - t0
    xdf = pd.DataFrame({'value': vtr, 'censored': ctr,
                        'cen_type': np.where(ctr, 'lt', 'not').astype(object)})
    for key, kw in (('D', {}), ('L', {'n_harmonics': 4})):
        t0 = time.perf_counter()
        try:
            res = _quiet_decompose(xdf, ttr, random_state=split, **kw)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                pred = res.predict(t[score])
            out[key] = V.rmse(pred, y_true)
            out[key + '_K'] = int(res.n_harmonics_used)
            out[key + '_error'] = None
        except Exception as e:  # noqa: BLE001
            out[key] = None
            out[key + '_error'] = f"{type(e).__name__}: {e}"
        out[key + '_s'] = time.perf_counter() - t0
    return 'real', out


def syn_job(args):
    k, rep = args
    rng = np.random.default_rng(990_000 + 1_000 * k + rep)
    t, tr, se, y_tspec, y_other, cens = V.design(k, rng)
    truth = tr + se
    out = {'design': k, 'rep': rep, 'n': int(t.size)}
    t0 = time.perf_counter()
    T, S = V.hl_fit(t, y_other, t, robust=True)
    out['REF'] = V.rmse(T + S, truth)
    out['REF_s'] = time.perf_counter() - t0
    if cens.any():
        x = pd.DataFrame({'value': y_tspec, 'censored': cens,
                          'cen_type': np.where(cens, 'lt', 'not').astype(object)})
    else:
        x = y_tspec
    for key, kw in (('D', {}), ('L', {'n_harmonics': 4})):
        t0 = time.perf_counter()
        try:
            res = _quiet_decompose(x, t, transform='none', random_state=rep, **kw)
            order = np.argsort(res.order)          # back to the design's order
            sig = (res.trend + res.seasonal)[order]
            out[key] = V.rmse(sig, truth)
            out[key + '_K'] = int(res.n_harmonics_used)
            out[key + '_error'] = None
        except Exception as e:  # noqa: BLE001
            out[key] = None
            out[key + '_error'] = f"{type(e).__name__}: {e}"
        out[key + '_s'] = time.perf_counter() - t0
    return 'syn', out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--procs', type=int, default=4)
    ap.add_argument('--real-splits', type=int, default=20)
    ap.add_argument('--syn-reps', type=int, default=100)
    ap.add_argument('--outdir', default=str(HERE / 'results'))
    a = ap.parse_args()
    od = Path(a.outdir)
    od.mkdir(parents=True, exist_ok=True)
    f_real, f_syn = od / 'part_a_real.jsonl', od / 'part_a_synthetic.jsonl'

    def done(path, keys):
        if not path.exists():
            return set()
        return {tuple(json.loads(l)[k] for k in keys) for l in path.read_text().splitlines()}

    dr, ds = done(f_real, ('record', 'split')), done(f_syn, ('design', 'rep'))
    jobs = [(real_job, (r, s)) for r in RECORDS for s in range(a.real_splits) if (r, s) not in dr]
    jobs += [(syn_job, (k, r)) for k in range(1, 21) for r in range(a.syn_reps) if (k, r) not in ds]
    print(f"{len(jobs)} jobs", flush=True)
    t0 = time.time()
    with mp.Pool(a.procs) as pool, f_real.open('a') as fr, f_syn.open('a') as fs:
        for i, (kind, res) in enumerate(pool.imap_unordered(_call, jobs, chunksize=1), 1):
            (fr if kind == 'real' else fs).write(json.dumps(res) + '\n')
            (fr if kind == 'real' else fs).flush()
            if i % 100 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} jobs, {time.time() - t0:.0f} s", flush=True)


def _call(job):
    fn, args = job
    return fn(args)


if __name__ == '__main__':
    main()
