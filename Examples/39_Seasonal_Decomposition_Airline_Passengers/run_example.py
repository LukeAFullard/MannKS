"""
Example 39: seasonal-trend decomposition outside water quality - monthly
international airline passengers, 1949-1960 (Box & Jenkins, 1976, Series G;
R datasets::AirPassengers, public domain).

Shows that MannKS.decompose agrees with statsmodels' STL on complete monthly
data, and that it changes much less than STL when months are missing.

Needs statsmodels (pip install statsmodels).  Writes README.md and figures.
"""
import os
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator
from statsmodels.tsa.seasonal import STL

import MannKS
from MannKS import _decompose as D

HERE = os.path.dirname(os.path.abspath(__file__))
BLUE, ORANGE = '#257de0', '#f47230'
N_SEEDS = 50


def quiet(fn, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return fn(*a, **k)


def style(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    if ax.get_yscale() == 'log':
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
        ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ''))


def stl_fit(log_y, keep=None):
    """STL needs every month: missing months are filled by linear interpolation first."""
    s = pd.Series(log_y if keep is None else np.where(keep, log_y, np.nan))
    return STL(s.interpolate(limit_direction='both').to_numpy(), period=12, robust=True).fit()


def day_month(day_of_year):
    ts = pd.Timestamp('2001-01-01') + pd.Timedelta(days=int(day_of_year) - 1)
    return f'{ts.day} {ts.strftime("%B")}'


def main():
    d = pd.read_csv(os.path.join(HERE, 'airpassengers_monthly.csv'))
    dates = pd.to_datetime(d['month'] + '-15')        # monthly totals: placed at mid-month
    y = d['passengers_thousands'].to_numpy(float)
    log_y = np.log(y)

    # 1-2. Decompose and plot ------------------------------------------------------
    res = quiet(MannKS.decompose, y, dates, random_state=0)
    res.plot(save_path=os.path.join(HERE, 'decomposition.png'))
    level = np.exp(res.trend)
    growth = level[-1] / level[0]
    seas = D.harmonics(np.linspace(0, 1, 366), res.n_harmonics_used) @ res.settings['coef']
    hi_pct, lo_pct = 100 * (np.exp(seas.max()) - 1), 100 * (np.exp(seas.min()) - 1)

    # 3. Same data with statsmodels' STL ---------------------------------------------
    stl = stl_fit(log_y)
    trend_diff = 100 * np.sqrt(np.mean((stl.trend - res.trend) ** 2))   # ln units x 100 ~ %
    month_idx = dates.dt.month.to_numpy() - 1
    stl_month = pd.Series(stl.seasonal).groupby(month_idx).mean().to_numpy()
    dec_month = pd.Series(res.seasonal).groupby(month_idx).mean().to_numpy()

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={'width_ratios': [2, 1]})
    a = ax[0]
    a.set_yscale('log')
    a.plot(dates, y, '.', color='#c4c4c4', ms=4, label='monthly passengers')
    a.plot(dates, np.exp(stl.trend), '-', color=ORANGE, lw=1.6, label='STL trend')
    a.plot(dates, level, '--', color=BLUE, lw=2, label='decompose() trend')
    style(a)
    a.set_ylabel('passengers (thousands)')
    a.set_title('Trend', loc='left', fontsize=10)
    a.legend(frameon=False, fontsize=8, loc='upper left')
    b = ax[1]
    months = np.arange(1, 13)
    b.plot(months, 100 * (np.exp(stl_month) - 1), 'o-', color=ORANGE, lw=1.4, ms=4, label='STL')
    b.plot(months, 100 * (np.exp(dec_month) - 1), 's--', color=BLUE, lw=1.4, ms=4, label='decompose()')
    b.axhline(0, color='#9a9a9a', lw=0.8)
    b.set_xticks(months, list('JFMAMJJASOND'))
    b.set_ylabel('% above / below trend')
    b.set_title('Seasonal pattern (average over the years)', loc='left', fontsize=10)
    style(b)
    b.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, 'stl_vs_decompose_complete.png'), dpi=150)
    plt.close(fig)

    # 4. Missing months ---------------------------------------------------------------
    full_dec = res.trend + res.seasonal
    full_stl = stl.trend + stl.seasonal
    rows = []
    for frac in (0.2, 0.4, 0.6):
        e_dec, e_stl = [], []
        for seed in range(N_SEEDS):
            keep = np.random.default_rng(seed).random(y.size) > frac
            r = quiet(MannKS.decompose, y[keep], dates[keep], random_state=0)
            p = quiet(r.predict, dates)
            ok = np.isfinite(p)                             # months inside the remaining span
            e_dec.append(np.sqrt(np.mean((p[ok] - full_dec[ok]) ** 2)))
            sf = stl_fit(log_y, keep)
            e_stl.append(np.sqrt(np.mean(((sf.trend + sf.seasonal)[ok] - full_stl[ok]) ** 2)))
        rows.append((f'{frac:.0%} of months missing at random ({N_SEEDS} random patterns)',
                     100 * np.mean(e_stl), 100 * np.mean(e_dec)))
    keep = np.ones(y.size, bool)
    keep[(dates.dt.year == 1954).to_numpy()] = False
    r = quiet(MannKS.decompose, y[keep], dates[keep], random_state=0)
    gap_stl = stl_fit(log_y, keep)
    rows.append(('All of 1954 missing', 100 * np.sqrt(np.mean((gap_stl.trend + gap_stl.seasonal - full_stl) ** 2)),
                 100 * np.sqrt(np.mean((quiet(r.predict, dates) - full_dec) ** 2))))
    table = '\n'.join(f'| {lab} | {a:.1f} % | {b:.1f} % |' for lab, a, b in rows)

    # Figure: one pattern with 40 % of months missing
    keep = np.random.default_rng(3).random(y.size) > 0.4
    r = quiet(MannKS.decompose, y[keep], dates[keep], random_state=0)
    s40 = stl_fit(log_y, keep)
    w = ((dates.dt.year >= 1953) & (dates.dt.year <= 1957)).to_numpy()
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.plot(dates[w], np.exp(full_dec[w]), '-', color='#191919', lw=2.2, label='fit to the complete data')
    ax.plot(dates[w], np.exp((s40.trend + s40.seasonal)[w]), '-', color=ORANGE, lw=1.4,
            label='STL after filling the gaps')
    ax.plot(dates[w], np.exp(quiet(r.predict, dates[w])), '--', color=BLUE, lw=2, label='decompose() on the months left')
    ax.plot(dates[w & keep], y[w & keep], 'o', color='#7a7a7a', ms=4, label='months kept')
    ax.plot(dates[w & ~keep], y[w & ~keep], 'x', color='#b0b0b0', ms=5, label='months removed')
    style(ax)
    ax.set_ylabel('passengers (thousands)')
    ax.legend(frameon=False, fontsize=8, ncol=3, loc='upper left')
    ax.set_ylim(top=ax.get_ylim()[1] * 1.12)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, 'missing_months.png'), dpi=150)
    plt.close(fig)

    md = f"""# Example 39: Seasonal decomposition beyond water quality (airline passengers)

`decompose` is not limited to water quality. Any series with a yearly cycle can be split into trend, seasonal
and remainder. This example uses the classic monthly airline-passenger series, 1949–1960: international
airline passengers in thousands (Box & Jenkins, 1976, Series G; R's `datasets::AirPassengers`).

The seasonal swings grow as traffic grows: the summer peak is a roughly constant *percentage* above the trend.
That is exactly what the log scale captures, and it is `decompose`'s default.

## 1. Decompose

```python
import pandas as pd, MannKS

d = pd.read_csv('airpassengers_monthly.csv')
dates = pd.to_datetime(d['month'] + '-15')      # monthly totals: date them at mid-month
res = MannKS.decompose(d['passengers_thousands'], dates)
res.plot(save_path='decomposition.png')
```

![Decomposition](decomposition.png)

## 2. What it shows

- **Trend:** traffic grew **{growth:.1f}×** over the 12 years, from about {level[0]:.0f} to about {level[-1]:.0f}
  thousand passengers a month once the seasonal cycle is removed.
- **Seasonal cycle:** the peak is around **{day_month(res.peak_day_of_year)}**, about **{hi_pct:.0f} %** above the trend,
  and the low is around **{day_month(res.trough_day_of_year)}**, about **{-lo_pct:.0f} %** below it. Because the analysis is on the
  log scale, the same percentages apply in 1949 and 1960, while the swing in passenger numbers grows with the trend.

## 3. Same answer as statsmodels' STL on complete monthly data

With regular, complete monthly data, statsmodels'
[STL](https://www.statsmodels.org/devel/examples/notebooks/generated/stl_decomposition.html) is the standard tool.
`decompose` agrees with it: the two trends differ by about {trend_diff:.1f} % on average (RMS), and the seasonal
patterns line up.

```python
from statsmodels.tsa.seasonal import STL
stl = STL(np.log(d['passengers_thousands']), period=12, robust=True).fit()
```

![STL vs decompose on complete data](stl_vs_decompose_complete.png)

## 4. When months are missing

Real series have gaps: missed reports, closures, changes in data collection. STL cannot run with missing months,
so they must first be filled in, usually by interpolation. `decompose` simply uses the months that exist.

The table removes months and measures how far each method's answer (trend + seasonal, over all months inside the
remaining span) moves away from its own answer on the complete data. Smaller means less affected by the missing data.
Values are RMS differences, roughly in percent.

| Months removed | STL (gaps interpolated) | `decompose` |
|---|---|---|
{table}

With months missing at random, STL's answer moves about three times as much, because interpolation flattens the
seasonal peaks in the filled months. With one whole year missing, both methods stay close to their complete-data
answer: STL fills in a straight line for the year, and both methods are smooth enough to bridge it.

One random pattern with 40 % of months removed:

![Missing months](missing_months.png)

## 5. Takeaway

- On complete monthly data, `decompose` gives the same picture as STL.
- With missing or irregular observations, it holds up better, because it works with the observations as they are,
  at their own dates.
- It also handles non-detects (Example 38). See [decomposition.md](../../decomposition.md) for the method and its
  references.

Data: Box, G. E. P. & Jenkins, G. M. (1976). *Time Series Analysis: Forecasting and Control*, Series G. Public
domain via R `datasets::AirPassengers`.
"""
    with open(os.path.join(HERE, 'README.md'), 'w') as fh:
        fh.write(md)
    print(md)


if __name__ == '__main__':
    main()
