"""
Evaluate the round-2 pass criteria (01_plan.md) and write 02_report.md and
figures/.  Reads results/*.jsonl only.

    python report2.py
"""
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RES, FIG = HERE / 'results', HERE / 'figures'
BLUE, ORANGE, GREY, INK, INK2 = '#257de0', '#f47230', '#9a9a9a', '#191919', '#666666'
NAMES = {1: '50% censored', 2: '50% censored, trend', 3: '40% censored', 4: '40% censored, trend',
         5: 'AR(1) 0.6', 6: 'AR(1) 0.45'}


def load(name):
    p = RES / name
    return pd.DataFrame([json.loads(l) for l in p.read_text().splitlines()]) if p.exists() else pd.DataFrame()


def style(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(GREY)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis='x', color='#e6e6e6', lw=0.8)
    ax.set_axisbelow(True)


def cover(df, col, beta):
    d = pd.DataFrame(list(df[col].dropna()))
    return float(((d.lo <= beta) & (beta <= d.hi)).mean()), float(d.reject.mean()), len(d)


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import MannKS, scipy, statsmodels
    verdicts, body = [], []

    # ---------------- Part A
    real, info, syn = load('part_a_real.jsonl'), load('part_a_records.jsonl'), load('part_a_synthetic.jsonl')
    err = int(real['D_error'].notna().sum() + real['L_error'].notna().sum())
    g = real.groupby('record').agg(REF=('REF', 'mean'), D=('D', 'mean'), L=('L', 'mean'),
                                   splits=('split', 'count'))
    g = g.join(info.set_index('record'))
    g['R_D'], g['R_L'] = g.D / g.REF, g.L / g.REF
    sites = g.index.str.split('_').str[0].nunique()
    gm, mx = float(np.exp(np.log(g.R_D).mean())), float(g.R_D.max())
    ok = gm <= 1.02 and mx <= 1.05 and err == 0
    verdicts.append(('A: new real records, geometric mean R ≤ 1.02 and max R ≤ 1.05',
                     f"{'PASS' if ok else 'FAIL'} (geometric mean {gm:.3f}, max {mx:.3f}; {len(g)} records "
                     f"from {sites} sites; {err} errors)"))
    body += ['## Part A: accuracy on new real records', '',
             f'{len(g)} records from {sites} sites (none used in round 1), {int(g.splits.max())} splits each. '
             'R = mean held-out RMSE of the method ÷ that of the §8 reference.', '',
             f'**D (defaults): geometric mean R = {gm:.3f}, max R = {mx:.3f}.** L (K = 4): geometric mean '
             f'{float(np.exp(np.log(g.R_L).mean())):.3f}, max {float(g.R_L.max()):.3f}.', '',
             '| Record | n | Censored | Censored, zero weight (whole record) | R (D) | R (L) |',
             '|---|---|---|---|---|---|']
    for rec, r in g.iterrows():
        body.append(f'| {rec} | {int(r.n)} | {r.prop_censored:.1%} | {int(r.n_censored_zero_weight)} | '
                    f'{r.R_D:.3f} | {r.R_L:.3f} |')
    body.append('')
    fig, ax = plt.subplots(figsize=(7, 7))
    y = np.arange(len(g))
    ax.axvline(1.0, color=GREY, lw=1)
    ax.axvline(1.05, color=GREY, lw=1, ls='--')
    ax.scatter(g.R_L, y, s=30, color=ORANGE, label='L: K fixed at 4', zorder=3, edgecolor='white', lw=1.5)
    ax.scatter(g.R_D, y, s=30, color=BLUE, label='D: defaults (pass rule)', zorder=4, edgecolor='white', lw=1.5)
    ax.set_yticks(y, g.index)
    ax.invert_yaxis()
    ax.set_xlabel('RMSE ratio, new ÷ reference (dashed: 1.05 maximum)', color=INK2, fontsize=9)
    ax.set_title('Round 2, Part A: held-out error on new USGS records', color=INK, fontsize=11, loc='left')
    style(ax)
    ax.legend(frameon=False, fontsize=8, loc='lower right')
    fig.tight_layout()
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / 'part_a_real.png', dpi=150)
    plt.close(fig)
    body += ['![Part A](figures/part_a_real.png)', '']

    s = syn.groupby('design').agg(REF=('REF', 'mean'), D=('D', 'mean'), L=('L', 'mean'))
    s['R_D'], s['R_L'] = s.D / s.REF, s.L / s.REF
    flagged = [f'D{int(k):02d}' for k in s.index[s.R_D > 1.10]]
    serr = int(syn['D_error'].notna().sum() + syn['L_error'].notna().sum())
    verdicts.append(('A: synthetic designs, new seeds (descriptive)',
                     f"flagged: {', '.join(flagged) or 'none'}; R (D) < 1 in {int((s.R_D < 1).sum())} of 20"))
    body += ['### Synthetic designs D01–D20, new seeds (descriptive)', '',
             f'Exceptions: {serr}. Flagged (R > 1.10): {", ".join(flagged) or "none"}.', '',
             '| Design | R (D) | R (L) |', '|---|---|---|']
    body += [f'| D{int(k):02d} | {r.R_D:.3f} | {r.R_L:.3f} |' for k, r in s.iterrows()]
    body.append('')

    # ---------------- Part B
    b = load('part_b.jsonl')
    rows, fails = [], []
    for c in range(1, 7):
        d = b[b.cell == c]
        ok_ = d[d.error.isna()]
        beta = float(d.beta.iloc[0])
        st = {'cell': c, 'runs': len(d), 'exc': int(d.error.notna().sum())}
        st['cov_D'], st['rej_D'], _ = cover(ok_, 'D', beta)
        st['cov_SK'], st['rej_SK'], _ = cover(ok_, 'SK', beta)
        st['cens'] = float(ok_.prop_censored.mean())
        st['guard_c'] = float(ok_.guard_censoring.mean())
        st['guard_a'] = float(ok_.guard_acf.mean())
        if c >= 5:
            st['cov_bb'], st['rej_bb'], _ = cover(ok_, 'D_bb', beta)
            st['cov_yw'], st['rej_yw'], _ = cover(ok_, 'D_yw', beta)
            st['cov_SKbb'], st['rej_SKbb'], st['n_SKbb'] = cover(ok_, 'SK_bb', beta)
        if st['exc'] > 0.01 * st['runs']:
            fails.append(f"C{c} exceptions")
        if c <= 4:
            if st['guard_c'] < 0.99:
                fails.append(f'C{c} guard')
            if st['cov_D'] < 0.90:
                fails.append(f'C{c} coverage')
        elif st['cov_bb'] < 0.90:
            fails.append(f'C{c} coverage')
        rows.append(st)
    R = {r['cell']: r for r in rows}
    verdicts.append(('B: C1–C4 censoring guard fires in ≥ 99% of runs',
                     'PASS' if all(R[c]['guard_c'] >= 0.99 for c in range(1, 5)) else 'FAIL'))
    verdicts.append(('B: C1–C4 D-global coverage ≥ 0.90',
                     'PASS' if all(R[c]['cov_D'] >= 0.90 for c in range(1, 5)) else 'FAIL'))
    verdicts.append(('B: C5–C6 D-global coverage ≥ 0.90 with block_bootstrap',
                     f"{'PASS' if all(R[c]['cov_bb'] >= 0.90 for c in (5, 6)) else 'FAIL'} "
                     f"(C5 {R[5]['cov_bb']:.3f}, C6 {R[6]['cov_bb']:.3f})"))
    verdicts.append(('B: exceptions ≤ 1% per cell', 'PASS' if not any('exceptions' in f for f in fails) else 'FAIL'))
    verdicts.append(('B: C5–C6 rejection > 0.10 flag (report only)',
                     f"D block bootstrap: C5 {R[5]['rej_bb']:.3f}, C6 {R[6]['rej_bb']:.3f}"))

    body += ['## Part B: the round-1 failures and new neighbours', '',
             '| Cell | Setting | Runs | Exceptions | Censored | Guard fired (censoring / acf) | D rejection '
             '| SK rejection | D coverage | SK coverage |', '|---|---|---|---|---|---|---|---|---|---|']
    for r in rows:
        body.append(f"| C{r['cell']} | {NAMES[r['cell']]} | {r['runs']} | {r['exc']} | {r['cens']:.0%} | "
                    f"{r['guard_c']:.0%} / {r['guard_a']:.0%} | {r['rej_D']:.3f} | {r['rej_SK']:.3f} | "
                    f"{r['cov_D']:.3f} | {r['cov_SK']:.3f} |")
    body += ['', 'Autocorrelation cells with corrections (β = 0):', '',
             '| Cell | D block bootstrap: rejection / coverage | D yue_wang: rejection / coverage | '
             'SK block bootstrap (first runs): rejection / coverage |', '|---|---|---|---|']
    for c in (5, 6):
        r = R[c]
        body.append(f"| C{c} {NAMES[c]} | {r['rej_bb']:.3f} / {r['cov_bb']:.3f} | {r['rej_yw']:.3f} / "
                    f"{r['cov_yw']:.3f} | {r['rej_SKbb']:.3f} / {r['cov_SKbb']:.3f} (n={r['n_SKbb']}) |")
    body.append('')

    head = ['# Decomposition validation, round 2: report', '',
            'Plan: `01_plan.md`. Generated by `report2.py` from `results/`.', '',
            f'Software: MannKS {MannKS.__version__}, numpy {np.__version__}, scipy {scipy.__version__}, '
            f'pandas {pd.__version__}, statsmodels {statsmodels.__version__}, Python {platform.python_version()}.',
            '', '## Verdicts', '', '| Criterion | Result |', '|---|---|']
    head += [f'| {k} | {v} |' for k, v in verdicts] + ['']
    (HERE / '02_report.md').write_text('\n'.join(head + body) + '\n')
    print('\n'.join(head))


if __name__ == '__main__':
    main()
