"""
Example 38: Seasonal-trend decomposition of a real water-quality record.

USGS 01491000 (Choptank River near Greensboro, MD), nitrate + nitrite
(mg/L as N), 1973-2023, from the Water Quality Portal snapshot in
validation/53_Decomposition (cleaned with data/clean_wq_panel.py).

Shows:
- `decompose` on ln(concentration), with the non-detect kept censored;
- seasonal amplitude and the day of the seasonal peak;
- the diagnostic plot;
- a trend test on the deseasonalised series, side by side with the
  Seasonal Kendall test (still the recommended default for seasonal data).

Generates README.md and decomposition.png in this folder.
"""
import os
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')

import MannKS

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def main():
    d = pd.read_csv(os.path.join(OUT_DIR, 'choptank_01491000_nitrate.csv'), parse_dates=['date'])
    x = pd.DataFrame({
        'value': d['value'].to_numpy(float),
        'censored': d['censored'].to_numpy(bool),
        'cen_type': np.where(d['censored'], 'lt', 'not').astype(object),
    })
    t = d['date']

    with warnings.catch_warnings(record=True) as w_log:
        warnings.simplefilter('always')
        res = MannKS.decompose(x, t, random_state=1)
    res.plot(save_path=os.path.join(OUT_DIR, 'decomposition.png'))

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        ds = MannKS.deseasonalized_trend_test(res, slope_scaling='year')
        ln_x = x.assign(value=np.log(x['value']))
        sk = MannKS.seasonal_trend_test(ln_x, t, season_type='month', slope_scaling='year')

    diag = res.diagnostics
    rows = [
        ('Observations', f"{diag['n']} ({int(res.censored.sum())} censored)"),
        ('Record', f"{t.min():%Y-%m-%d} to {t.max():%Y-%m-%d} ({diag['span_years']:.1f} years)"),
        ('Harmonics used (K) / phase-coverage cap', f"{res.n_harmonics_used} / {res.K_max}"),
        ('Seasonal amplitude (max − min, ln units)', f"{res.seasonal_amplitude:.3f}"),
        ('Seasonal ratio, peak ÷ trough', f"{res.seasonal_amplitude_ratio:.2f}"),
        ('Seasonal peak / trough (day of year)', f"{res.peak_day_of_year} / {res.trough_day_of_year}"),
        ('Share of zero robustness weights', f"{diag['share_zero_weights']:.1%}"),
        ('Lag-1 autocorrelation of the remainder', f"{diag['acf1_remainder']:.2f}"),
    ]
    tests = [
        ('Seasonal Kendall (monthly seasons, ln data)', sk),
        ('Mann-Kendall + ATS on deseasonalised series', ds),
    ]

    md = ['# Example 38: Seasonal-trend decomposition of a real water-quality record', '',
          '`decompose` splits an irregularly sampled series into **trend + seasonal + remainder**. It is a '
          'robust, censoring-aware harmonic + local-regression decomposition: annual harmonics for the '
          'seasonal part, a robust local-linear smoother with a time-based window for the trend, and '
          'backfitting with one shared set of robustness weights. Non-detects are imputed from residuals '
          'around the fitted model (with the optional `ndimpute` package) only to estimate the components; '
          'they **stay censored** in the deseasonalised series.', '',
          'It is opt-in. The **Seasonal Kendall test remains the recommended trend test for seasonal data**. '
          'Use `decompose` to describe and visualise seasonality, to deseasonalise a series for segmented or '
          'rolling analyses, and to check robustness to outliers. See [decomposition.md](../../decomposition.md).',
          '', '## Data', '',
          'USGS 01491000, Choptank River near Greensboro, MD: nitrate + nitrite (mg/L as N), from the Water '
          'Quality Portal snapshot used in `validation/53_Decomposition`.', '',
          '## Code', '', '```python',
          'import numpy as np, pandas as pd, MannKS',
          "d = pd.read_csv('choptank_01491000_nitrate.csv', parse_dates=['date'])",
          "x = pd.DataFrame({'value': d['value'], 'censored': d['censored'],",
          "                  'cen_type': np.where(d['censored'], 'lt', 'not')})",
          "res = MannKS.decompose(x, d['date'], random_state=1)   # transform='log' by default",
          "res.plot(save_path='decomposition.png')",
          '',
          '# Trend test on the deseasonalised series (censored values stay censored):',
          "ds = MannKS.deseasonalized_trend_test(res, slope_scaling='year')   # experimental",
          '# ...equivalent to:',
          '# xd, td = res.deseasonalized_series(); MannKS.trend_test(xd, td, slope_scaling="year")',
          '```', '', '## Seasonal description', '', '| Quantity | Value |', '|---|---|']
    md += [f'| {k} | {v} |' for k, v in rows]
    md += ['', '![Decomposition](decomposition.png)', '',
           'The panels show the data with the fitted trend + seasonal (censored values as open '
           'triangles at their detection limit), the trend, the seasonal component, the remainder '
           '(points with zero robustness weight marked), and the seasonal cycle by day of year.', '',
           '## Trend tests side by side', '',
           '`deseasonalized_trend_test` is **experimental**; Seasonal Kendall is the recommended test. '
          'Both are run on ln(concentration), so the slope is in ln units per year (100 × slope ≈ % per year).', '',
           '| Test | Trend | p | Slope (ln units / yr) | 95% CI |', '|---|---|---|---|---|']
    for name, r in tests:
        md.append(f'| {name} | {r.trend} | {r.p:.2g} | {r.slope:.4f} | '
                  f'[{r.lower_ci:.4f}, {r.upper_ci:.4f}] |')
    md += ['', '`slope_scaling="year"` uses 365.25-day years. The deseasonalised test uses all '
           'observations, whereas Seasonal Kendall compares values only within the same month.', '']
    if res.warnings or w_log:
        md += ['## Warnings and notes from `decompose`', '']
        md += [f'- {m}' for m in res.warnings] + [f'- note: {m}' for m in res.analysis_notes]
        md.append('')
    md += ['## Notes', '',
           '- With `seasonal="time_varying"` the harmonic coefficients may change over the record '
           '(window `seasonal_window_years`, default 7). Use it only when the seasonal pattern is known '
           'or tested (`seasonal="auto"`) to change.',
           '- `n_boot > 0` adds block-bootstrap bands for trend and seasonal. They do not include '
           'smoothing bias at the record ends or inside long gaps.',
           '- If the remainder is autocorrelated, use `autocorr_method="block_bootstrap"` in the trend '
           'test. Even corrected tests over-reject under strong autocorrelation.',
           '- With heavy censoring (more than about 30 %), use Seasonal Kendall: the deseasonalised test '
           'becomes conservative because the shifted detection limits overlap the detected values.', '']
    with open(os.path.join(OUT_DIR, 'README.md'), 'w') as fh:
        fh.write('\n'.join(md))
    print('\n'.join(md))


if __name__ == '__main__':
    main()
