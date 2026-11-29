"""
Evaluate the pre-registered pass criteria (02_validation_plan.md) and write
03_validation_report.md plus figures/.  Reads results/*.jsonl only.

    python report.py
"""
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
RES = HERE / 'results'
FIG = HERE / 'figures'
BLUE, ORANGE, GREY, INK, INK2 = '#257de0', '#f47230', '#9a9a9a', '#191919', '#666666'
SIZE_CELLS = [1, 2, 3, 4, 5, 6, 7, 9, 10, 11]
NAMES = {1: 'base', 2: 'sparse 4/yr', 3: 'storm bursts', 4: 'winter-sparse',
         5: 'evolving seasonality', 6: 't3 noise', 7: '10% outliers', 8: 'AR(1) 0.6',
         9: '25% censored', 10: '50% censored', 11: 'DL change', 12: 'base, trend',
         13: '25% cens., trend', 14: '50% cens., trend', 15: 'base, auto',
         16: 'evolving, auto'}


def load(name):
    p = RES / name
    return [json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for i, j in enumerate(order):
        running = max(running, (len(p) - i) * p[j])
        adj[j] = min(1.0, running)
    return adj


def fmt(x, d=3):
    return '–' if x is None or (isinstance(x, float) and not np.isfinite(x)) else f'{x:.{d}f}'


def style(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(GREY)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis='x', color='#e6e6e6', lw=0.8)
    ax.set_axisbelow(True)


# ----------------------------------------------------------------------------- Part A
def part_a(lines, verdicts):
    import matplotlib.pyplot as plt
    real = pd.DataFrame(load('part_a_real.jsonl'))
    syn = pd.DataFrame(load('part_a_synthetic.jsonl'))
    lines += ['## Part A: decomposition accuracy against the §8 reference', '']
    if real.empty:
        lines += ['No Part A results.', '']
        verdicts.append(('A: real records', 'NOT RUN'))
        return
    err = int(real['D_error'].notna().sum() + real['L_error'].notna().sum())
    g = real.groupby('record').agg(REF=('REF', 'mean'), D=('D', 'mean'), L=('L', 'mean'),
                                   cens=('prop_censored', 'first'), splits=('split', 'count'),
                                   K=('D_K', 'median'))
    g['R_D'] = g['D'] / g['REF']
    g['R_L'] = g['L'] / g['REF']
    gm = float(np.exp(np.mean(np.log(g['R_D']))))
    mx = float(g['R_D'].max())
    ok = gm <= 1.02 and mx <= 1.05 and err == 0 and len(g) == 17
    verdicts.append(('A: real records (geometric mean R ≤ 1.02 and max R ≤ 1.05)',
                     f"{'PASS' if ok else 'FAIL'} (geometric mean {gm:.3f}, max {mx:.3f}, "
                     f"{len(g)} records, {err} errors)"))
    lines += ['### A.1 Real records (pass rule)', '',
              f'{len(g)} records × {int(g.splits.max())} splits. RMSE on ln(concentration) of held-out '
              'detected values inside the training span. R = mean RMSE of the method ÷ mean RMSE of '
              'the reference.', '',
              f'**Configuration D (defaults): geometric mean R = {gm:.3f}, maximum R = {mx:.3f}.** '
              f'Configuration L (K = 4): geometric mean R = '
              f'{float(np.exp(np.mean(np.log(g["R_L"])))):.3f}, maximum {float(g["R_L"].max()):.3f}. '
              f'Exceptions: {err}.', '',
              '| Record | Censored | RMSE ref | RMSE D | RMSE L | R (D) | R (L) | K used (D, median) |',
              '|---|---|---|---|---|---|---|---|']
    for rec, r in g.iterrows():
        lines.append(f'| {rec} | {r.cens:.1%} | {r.REF:.4f} | {r.D:.4f} | {r.L:.4f} | '
                     f'{r.R_D:.3f} | {r.R_L:.3f} | {r.K:.0f} |')
    lines.append('')

    fig, ax = plt.subplots(figsize=(7, 5.2))
    y = np.arange(len(g))
    ax.axvline(1.0, color=GREY, lw=1)
    ax.axvline(1.05, color=GREY, lw=1, ls='--')
    ax.text(1.05, len(g) - 0.3, ' max allowed (1.05)', color=INK2, fontsize=8, va='bottom')
    ax.scatter(g['R_L'], y, s=36, color=ORANGE, label='L: K fixed at 4', zorder=3,
               edgecolor='white', linewidth=1.5)
    ax.scatter(g['R_D'], y, s=36, color=BLUE, label='D: defaults (pass rule)', zorder=4,
               edgecolor='white', linewidth=1.5)
    ax.set_yticks(y, g.index)
    ax.invert_yaxis()
    ax.set_xlabel('RMSE ratio, new ÷ reference (below 1 = better)', color=INK2, fontsize=9)
    ax.set_title('Part A: held-out prediction error on 17 USGS records', color=INK, fontsize=11,
                 loc='left')
    style(ax)
    ax.legend(frameon=False, fontsize=8, loc='lower right')
    fig.tight_layout()
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / 'part_a_real.png', dpi=150)
    plt.close(fig)
    lines += ['![Part A real records](figures/part_a_real.png)', '']

    if not syn.empty:
        s = syn.groupby('design').agg(REF=('REF', 'mean'), D=('D', 'mean'), L=('L', 'mean'),
                                      reps=('rep', 'count'))
        s['R_D'] = s['D'] / s['REF']
        s['R_L'] = s['L'] / s['REF']
        serr = int(syn['D_error'].notna().sum() + syn['L_error'].notna().sum())
        flagged = [int(k) for k in s.index[s['R_D'] > 1.10]]
        lines += ['### A.2 Synthetic designs D01–D20 (descriptive)', '',
                  'RMSE of the estimated signal (trend + seasonal) against the truth at the observation '
                  f'times, {int(s.reps.max())} replicates per design. Designs with R (D) > 1.10 are '
                  f'flagged: **{", ".join(f"D{k:02d}" for k in flagged) or "none"}**. Exceptions: {serr}.',
                  '', '| Design | RMSE ref | RMSE D | RMSE L | R (D) | R (L) | flag |', '|---|---|---|---|---|---|---|']
        for k, r in s.iterrows():
            lines.append(f'| D{int(k):02d} | {r.REF:.4f} | {r.D:.4f} | {r.L:.4f} | {r.R_D:.3f} | '
                         f'{r.R_L:.3f} | {"**> 1.10**" if r.R_D > 1.10 else ""} |')
        lines.append('')
        verdicts.append(('A: synthetic designs (descriptive)',
                         f'flagged: {", ".join(f"D{k:02d}" for k in flagged) or "none"}'))


# ----------------------------------------------------------------------------- Part B
def part_b(lines, verdicts):
    import matplotlib.pyplot as plt
    rows = load('part_b.jsonl')
    lines += ['## Part B: trend inference (lean Monte Carlo)', '']
    if not rows:
        lines += ['No Part B results.', '']
        verdicts.append(('B', 'NOT RUN'))
        return
    df = pd.DataFrame(rows)
    stats = {}
    for c in range(1, 17):
        d = df[df.cell == c]
        ok = d[d.error.isna()]
        st = {'n': len(d), 'failed': int(d.error.notna().sum()),
              'fail_share': float(d.error.notna().mean()) if len(d) else np.nan}
        if c <= 14 and len(ok):
            D = pd.DataFrame(list(ok['D']))
            SK = pd.DataFrame(list(ok['SK']))
            beta = float(ok.beta.iloc[0])
            st.update(rej=int(D.reject.sum()), m=len(D), rate=float(D.reject.mean()),
                      sk_rate=float(SK.reject.mean()),
                      cover=float(((D.lo <= beta) & (beta <= D.hi)).mean()),
                      sk_cover=float(((SK.lo <= beta) & (beta <= SK.hi)).mean()),
                      K=float(ok.K.median()), sec=float(ok.decompose_seconds.mean()),
                      cens=float(ok.prop_censored.mean()), beta=beta)
            if c == 8:
                Y = pd.DataFrame(list(ok['D_yw']))
                st['rate_yw'] = float(Y.reject.mean())
                st['cover_yw'] = float(((Y.lo <= beta) & (beta <= Y.hi)).mean())
                bb = ok[ok['SK_bb'].notna()] if 'SK_bb' in ok else ok.iloc[:0]
                BB = pd.DataFrame(list(bb['SK_bb'])) if len(bb) else None
                st['sk_bb_rate'] = float(BB.reject.mean()) if len(bb) else np.nan
                st['sk_bb_cover'] = float(((BB.lo <= beta) & (beta <= BB.hi)).mean()) if len(bb) else np.nan
                st['sk_bb_n'] = len(bb)
        if c >= 15 and len(ok):
            st.update(m=len(ok), tv=float((ok.mode_used == 'time_varying').mean()),
                      auto_failed=int(ok.auto_failed.sum()))
        stats[c] = st

    # size
    pv = [binomtest(stats[c]['rej'], stats[c]['m'], 0.05).pvalue for c in SIZE_CELLS]
    adj = holm(pv)
    size_fail = []
    for c, pa in zip(SIZE_CELLS, adj):
        stats[c]['p_holm'] = float(pa)
        outside = not 0.03 <= stats[c]['rate'] <= 0.07
        stats[c]['size_fail'] = bool(outside and pa < 0.05)
        if stats[c]['size_fail']:
            size_fail.append(c)
    pooled = sum(stats[c]['rej'] for c in SIZE_CELLS) / sum(stats[c]['m'] for c in SIZE_CELLS)
    verdicts.append(('B: size, 10 cells (window [0.03, 0.07] + Holm binomial)',
                     'PASS' if not size_fail else 'FAIL: ' + ', '.join(f'B{c:02d}' for c in size_fail)))
    verdicts.append(('B: size pooled over the 10 cells in [0.04, 0.06]',
                     f"{'PASS' if 0.04 <= pooled <= 0.06 else 'FAIL'} ({pooled:.4f})"))
    cov_fail = []
    for c in range(1, 15):
        cv = stats[c]['cover_yw'] if c == 8 else stats[c]['cover']
        if cv < 0.90:
            cov_fail.append(c)
    verdicts.append(('B: coverage ≥ 0.90 in B01–B14 (B08 with yue_wang)',
                     'PASS' if not cov_fail else 'FAIL: ' + ', '.join(f'B{c:02d}' for c in cov_fail)))
    b11 = stats[11]
    p11 = binomtest(b11['rej'], b11['m'], 0.05, alternative='greater').pvalue
    verdicts.append(('B: false trend under DL change (B11) ≤ 0.07',
                     f"{'FAIL' if (b11['rate'] > 0.07 and p11 < 0.05) else 'PASS'} "
                     f"(rate {b11['rate']:.3f}, one-sided p {p11:.3f})"))
    verdicts.append(('B: auto picks time-varying in ≤ 10% of B15 runs',
                     f"{'PASS' if stats[15]['tv'] <= 0.10 else 'FAIL'} ({stats[15]['tv']:.3f} of "
                     f"{stats[15]['m']})"))
    fails = [c for c in range(1, 17) if stats[c]['fail_share'] > 0.01]
    verdicts.append(('B: exceptions ≤ 1% of runs in every cell',
                     'PASS' if not fails else 'FAIL: ' + ', '.join(f'B{c:02d}' for c in fails)))
    ar = stats[8]
    verdicts.append(('B08 AR(1) flag (> 0.10, report only)',
                     f"D-global {ar['rate']:.3f}, D-global yue_wang {ar['rate_yw']:.3f}, "
                     f"SK {ar['sk_rate']:.3f}, SK block bootstrap {fmt(ar['sk_bb_rate'])} "
                     f"(n={ar['sk_bb_n']})"))

    lines += ['Rejection rate at α = 0.05, 95% slope-interval coverage of the true β (ln-units per year), '
              'for D-global (`deseasonalized_trend_test` on `decompose` defaults) and the existing Seasonal '
              'Kendall test (SK). β = 0 in B01–B11; β = 0.025 in B12–B14 (there the rejection rate is power).',
              '', '| Cell | Setting | Runs | Exceptions | Censored | K (median) | D rejection | SK rejection | '
              'D coverage | SK coverage | Holm p (size) | decompose s/run |',
              '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for c in range(1, 15):
        s = stats[c]
        lines.append(f"| B{c:02d} | {NAMES[c]} | {s['m']} | {s['failed']} | {s['cens']:.0%} | {s['K']:.0f} | "
                     f"{s['rate']:.3f} | {s['sk_rate']:.3f} | {s['cover']:.3f} | {s['sk_cover']:.3f} | "
                     f"{fmt(s.get('p_holm'))} | {s['sec']:.2f} |")
    lines += ['', f"B08 with autocorrelation correction: D-global (`yue_wang`) rejection {ar['rate_yw']:.3f}, "
              f"coverage {ar['cover_yw']:.3f}; SK (`block_bootstrap`, first {ar['sk_bb_n']} runs) rejection "
              f"{fmt(ar['sk_bb_rate'])}, coverage {fmt(ar['sk_bb_cover'])}.", '',
              f"Auto mode: B15 (constant seasonality) chose time-varying in {stats[15]['tv']:.1%} of "
              f"{stats[15]['m']} runs; B16 (evolving seasonality, descriptive) in {stats[16]['tv']:.1%} of "
              f"{stats[16]['m']} runs. Failed bootstrap replicates: {stats[15]['auto_failed'] + stats[16]['auto_failed']}.",
              '']

    cells = list(range(1, 15))
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.6), sharey=True)
    y = np.arange(len(cells))
    ax = axes[0]
    ax.axvspan(0.03, 0.07, color='#efefef', lw=0)
    ax.axvline(0.05, color=GREY, lw=1)
    ax.scatter([stats[c]['sk_rate'] for c in cells], y, s=36, color=ORANGE, label='Seasonal Kendall',
               zorder=3, edgecolor='white', linewidth=1.5)
    ax.scatter([stats[c]['rate'] for c in cells], y, s=36, color=BLUE, label='D-global', zorder=4,
               edgecolor='white', linewidth=1.5)
    ax.set_yticks(y, [f'B{c:02d} {NAMES[c]}' for c in cells])
    ax.invert_yaxis()
    ax.set_xlabel('rejection rate (B12–B14: power)', color=INK2, fontsize=9)
    ax.set_title('Rejection rate (band: 0.03–0.07)', color=INK, fontsize=10, loc='left')
    style(ax)
    ax.legend(frameon=False, fontsize=8, loc='upper right')
    ax = axes[1]
    ax.axvline(0.90, color=GREY, lw=1, ls='--')
    ax.axvline(0.95, color=GREY, lw=1)
    ax.scatter([stats[c]['sk_bb_cover'] if c == 8 else stats[c]['sk_cover'] for c in cells], y, s=36,
               color=ORANGE, zorder=3,
               edgecolor='white', linewidth=1.5)
    ax.scatter([stats[c]['cover_yw'] if c == 8 else stats[c]['cover'] for c in cells], y, s=36,
               color=BLUE, zorder=4, edgecolor='white', linewidth=1.5)
    ax.set_xlabel('95% slope-interval coverage (dashed: 0.90 minimum)', color=INK2, fontsize=9)
    ax.set_title('Coverage (B08: with autocorrelation correction for both)', color=INK, fontsize=10, loc='left')
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG / 'part_b.png', dpi=150)
    plt.close(fig)
    lines += ['![Part B rejection and coverage](figures/part_b.png)', '']


def main():
    import matplotlib
    matplotlib.use('Agg')
    import MannKS, scipy, statsmodels
    lines, verdicts = [], []
    body = []
    part_a(body, verdicts)
    part_b(body, verdicts)
    head = ['# Decomposition validation report', '',
            'Pre-registered plan: `02_validation_plan.md`. Generated by `report.py` from `results/`.', '',
            f'Software: MannKS {MannKS.__version__}, numpy {np.__version__}, scipy {scipy.__version__}, '
            f'pandas {pd.__version__}, statsmodels {statsmodels.__version__}, Python {platform.python_version()}.',
            '', '## Verdicts', '', '| Criterion | Result |', '|---|---|']
    head += [f'| {k} | {v} |' for k, v in verdicts]
    head.append('')
    (HERE / '03_validation_report.md').write_text('\n'.join(head + body) + '\n')
    print('\n'.join(head))


if __name__ == '__main__':
    main()
