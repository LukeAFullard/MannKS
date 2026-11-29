"""
How well does decompose() recover a known nonlinear trend?

Uses synthetic designs from designs_v3.py (true trend known), 20 replicates
each, and writes figures/nonlinear_trend.png plus a markdown table to stdout.

    python trend_recovery.py
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import designs_v3 as V  # noqa: E402
import MannKS  # noqa: E402

DESIGNS = {1: 'Rise plus an 11-year cycle', 13: 'Same, plus a faster 4-year cycle',
           12: 'A sudden step of +0.6', 6: 'A 3-year gap in the data'}


def fit(k, r):
    t, tr, se, y, _, _ = V.design(k, np.random.default_rng(990_000 + 1_000 * k + r))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        res = MannKS.decompose(y, t, transform='none', random_state=r)
    return t, tr, se, y, res.trend[np.argsort(res.order)]


def main():
    print('| True trend | How far the trend moves | Average trend error (RMSE) |')
    print('|---|---|---|')
    for k, label in DESIGNS.items():
        err, span = [], []
        for r in range(20):
            t, tr, _, _, est = fit(k, r)
            err.append(np.sqrt(np.mean((est - tr) ** 2)))
            span.append(tr.max() - tr.min())
        print(f'| {label} | {np.mean(span):.2f} | {np.mean(err):.2f} |')

    t, tr, se, y, est = fit(13, 0)
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(t, y - se, '.', color='#c8c8c8', ms=3, label='data minus true seasonal')
    ax.plot(t, tr, '-', color='#191919', lw=2, label='true trend')
    ax.plot(t, est, '-', color='#257de0', lw=2, label='decompose() trend')
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.set_xlabel('year')
    ax.set_ylabel('ln value')
    ax.legend(frameon=False, fontsize=8, ncol=3, loc='upper left')
    ax.set_title('Recovering a nonlinear trend (rise + 11-yr and 4-yr cycles), noise SD 0.3',
                 loc='left', fontsize=10)
    fig.tight_layout()
    (HERE / 'figures').mkdir(exist_ok=True)
    fig.savefig(HERE / 'figures' / 'nonlinear_trend.png', dpi=150)


if __name__ == '__main__':
    main()
