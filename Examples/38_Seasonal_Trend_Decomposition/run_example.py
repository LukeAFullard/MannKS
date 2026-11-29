"""
Example 38: trend, seasonal cycle and remainder of an irregularly sampled
water-quality record with MannKS.decompose, compared with statsmodels STL.

Data: USGS 01594440, Patuxent River near Bowie, MD - total phosphorus
(mg/L as P), 1978-2023 (Water Quality Portal snapshot in
validation/53_Decomposition).

Needs statsmodels for the STL comparison (pip install statsmodels).
Writes README.md and the figures in this folder.
"""
import calendar
import os
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import STL

import MannKS
from MannKS import _decompose as D

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'validation', '53_Decomposition'))
import designs_v3 as V  # noqa: E402  (synthetic records with a known true trend and seasonal)

BLUE, ORANGE, GREY = '#257de0', '#f47230', '#9a9a9a'


def month_name(day_of_year):
    return calendar.month_name[(pd.Timestamp('2001-01-01') + pd.Timedelta(days=int(day_of_year) - 1)).month]


def quiet(fn, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return fn(*a, **k)


def stl_route(t_years, y):
    """What STL needs: one value per month, no gaps (monthly median, empty months interpolated)."""
    month = np.floor((t_years - 2000.0) * 12).astype(int)
    full = pd.Series(y).groupby(month).median().reindex(range(month.min(), month.max() + 1))
    empty = full.isna().to_numpy()
    full = full.interpolate(limit_direction='both')
    res = STL(full.to_numpy(), period=12, robust=True, trend=37, seasonal=999).fit()
    m_years = 2000.0 + (full.index.to_numpy() + 0.5) / 12
    i = month - month.min()
    return res, m_years, empty, i


def style(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    if ax.get_yscale() == 'log':
        from matplotlib.ticker import FuncFormatter, LogLocator
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
        ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ''))


def main():
    # 1. Load -------------------------------------------------------------------
    d = pd.read_csv(os.path.join(HERE, 'patuxent_01594440_phosphorus.csv'), parse_dates=['date'])
    x = pd.DataFrame({'value': d['value'], 'censored': d['censored'],
                      'cen_type': np.where(d['censored'], 'lt', 'not')})
    per_year = d.groupby(d['date'].dt.year).size()

    # 2. Decompose and plot ---------------------------------------------------------
    res = quiet(MannKS.decompose, x, d['date'], random_state=1)
    res.plot(save_path=os.path.join(HERE, 'decomposition.png'))

    # 3. Read the results ---------------------------------------------------------
    years = np.arange(1980, 2025, 5)
    typical = np.exp(np.interp(years + 0.5, res.t_years, res.trend))
    g = np.arange(1979.0, 2018.0, 0.25)                      # biggest 5-year fall
    tr_g = np.interp(g, res.t_years, res.trend)
    drop5 = np.exp(np.interp(g + 5, res.t_years, res.trend) - tr_g)
    j = int(np.argmin(drop5))
    fall_from, fall_to, fall_pct = int(round(g[j])), int(round(g[j] + 5)), 100 * (1 - drop5[j])
    sk = quiet(MannKS.seasonal_trend_test, x.assign(value=np.log(x['value'])), d['date'],
               slope_scaling='year')
    sk_pct = 100 * (np.exp(sk.slope) - 1)
    peak, low = month_name(res.peak_day_of_year), month_name(res.trough_day_of_year)
    peak_pct = 100 * (np.exp(np.max(D.harmonics(np.linspace(0, 1, 366), res.n_harmonics_used)
                                    @ res.settings['coef'])) - 1)
    n_out = int(np.sum(res.weights[~res.censored] == 0))

    # Figure: trend vs the single Seasonal Kendall slope
    ty = res.t_years
    gr = np.linspace(ty[0], ty[-1], 3000)
    to_dt = lambda yy: np.datetime64('2000-01-01') + ((np.asarray(yy) - 2000) * 365.2425 * 86400).astype('int64').astype('timedelta64[s]')  # noqa: E731
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.set_yscale('log')
    ax.plot(d['date'], d['value'], '.', color='#c4c4c4', ms=3, label='samples')
    ax.plot(to_dt(gr), np.exp(np.interp(gr, ty, res.trend)), '-', color=BLUE, lw=2.2,
            label='decompose(): trend (typical level)')
    med_t, med_y = np.median(ty), np.median(np.log(d['value']))
    ax.plot(to_dt(gr), np.exp(med_y + sk.slope * (gr - med_t)), '--', color=ORANGE, lw=1.6,
            label=f'Seasonal Kendall: one slope, {sk_pct:+.1f}% per year')
    style(ax)
    ax.set_ylabel('total phosphorus (mg/L)')
    ax.legend(frameon=False, fontsize=8, loc='upper right')
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, 'trend_vs_seasonal_kendall.png'), dpi=150)
    plt.close(fig)

    # Does the seasonal pattern change over the years?
    auto = quiet(MannKS.decompose, x, d['date'], seasonal='auto', n_boot_auto=99, random_state=1)
    tv = quiet(MannKS.decompose, x, d['date'], seasonal='time_varying', random_state=1)
    ratios = tv.seasonal_by_year['amplitude_ratio']

    # 4. STL on the same record ---------------------------------------------------
    stl, m_years, empty, idx = stl_route(ty, np.log(d['value'].to_numpy()))
    n_months, n_empty = empty.size, int(empty.sum())
    n_multi = int((pd.Series(np.floor((ty - 2000) * 12)).value_counts() > 1).sum())
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.set_yscale('log')
    ax.plot(d['date'], d['value'], '.', color='#d6d6d6', ms=3, label='samples')
    ax.plot(to_dt(m_years[empty]), np.exp(stl.trend[empty]), '|', color=GREY, ms=8,
            label='months with no sample (filled by interpolation for STL)')
    ax.plot(to_dt(m_years), np.exp(stl.trend), '-', color=ORANGE, lw=1.6, label='STL trend (monthly series)')
    ax.plot(to_dt(gr), np.exp(np.interp(gr, ty, res.trend)), '-', color=BLUE, lw=2.2, label='decompose() trend')
    style(ax)
    ax.set_ylabel('total phosphorus (mg/L)')
    ax.legend(frameon=False, fontsize=8, loc='upper right')
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, 'stl_vs_decompose_patuxent.png'), dpi=150)
    plt.close(fig)

    # Figure: one sparse synthetic record (about 4 samples a year) with a known true signal
    t, tr, se, y_cens, y_half, c = V.design(3, np.random.default_rng(990_000 + 3_000))
    st, m_years, emp, i = stl_route(t, y_half)
    dec = quiet(MannKS.decompose, y_cens, t, transform='none', random_state=0)
    t0 = float(t[0])
    gg = np.linspace(2005, 2013, 2000)
    truth = (0.02 * (gg - t0) + 0.3 * np.sin(2 * np.pi * (gg - t0) / 11)
             + 0.6 * np.cos(2 * np.pi * gg) + 0.2 * np.sin(4 * np.pi * gg + 0.5))
    w = (m_years >= 2005) & (m_years <= 2013)
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.plot(gg, truth, '-', color='#191919', lw=2, label='true signal')
    ax.plot(m_years[w], (st.trend + st.seasonal)[w], '-', color=ORANGE, lw=1.4, label='STL (monthly grid)')
    ax.plot(m_years[w & emp], (st.trend + st.seasonal)[w & emp], 'o', mfc='white', color=ORANGE, ms=4,
            label='months STL had to invent')
    ax.plot(gg, quiet(dec.predict, gg), '-', color=BLUE, lw=2, label='decompose()')
    inw = (t >= 2005) & (t <= 2013)
    ax.plot(t[inw], y_cens[inw], 'o', color='#7a7a7a', ms=5, label='samples')
    style(ax)
    ax.set_xlabel('year')
    ax.set_ylabel('ln value')
    ax.legend(frameon=False, fontsize=8, ncol=3, loc='upper left')
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, 'stl_vs_decompose_sparse.png'), dpi=150)
    plt.close(fig)
    sparse_err = (V.rmse(st.trend[i] + st.seasonal[i], tr + se),
                  V.rmse((dec.trend + dec.seasonal)[np.argsort(dec.order)], tr + se))

    # Known-truth comparison on synthetic records (validation designs)
    designs = {2: 'Regular monthly sampling (STL\'s home ground)', 4: 'Monthly plus storm bursts',
               7: 'Real sampling dates (USGS 01646580)', 1: 'Random dates, about 12 per year',
               5: 'Winter months mostly missing', 6: 'A 3-year gap',
               3: 'Sparse: about 4 random samples per year', 18: '25 % non-detects'}
    rows = []
    for k, label in designs.items():
        e_stl, e_dec, fill = [], [], []
        for r in range(20):
            t, tr, se, y_cens, y_half, c = V.design(k, np.random.default_rng(990_000 + 1_000 * k + r))
            st, _, emp, i = stl_route(t, y_half)          # STL: non-detects at half the limit
            xx = (pd.DataFrame({'value': y_cens, 'censored': c, 'cen_type': np.where(c, 'lt', 'not')})
                  if c.any() else y_cens)
            dec = quiet(MannKS.decompose, xx, t, transform='none', random_state=r)
            o = np.argsort(dec.order)
            e_stl.append(V.rmse(st.trend[i] + st.seasonal[i], tr + se))
            e_dec.append(V.rmse((dec.trend + dec.seasonal)[o], tr + se))
            fill.append(emp.mean())
        rows.append((label, np.mean(fill), np.mean(e_stl), np.mean(e_dec)))
    table = '\n'.join(f'| {lab} | {f:.0%} | {a:.3f} | {b:.3f} | {a / b:.1f}× |' for lab, f, a, b in rows)

    # 5. Non-detects without substitution (25% censored, two detection limits) ---
    rng_c = np.random.default_rng(7)
    tc = np.sort(2005.0 + rng_c.uniform(0, 15, 180))
    yc_true = np.exp(-1.2 + 0.03 * (tc - 2005) + 0.7 * np.cos(2 * np.pi * tc) + rng_c.normal(0, 0.25, tc.size))
    dl1, dl2 = np.quantile(yc_true[tc < 2012.5], 0.30), np.quantile(yc_true[tc >= 2012.5], 0.20)
    dl = np.where(tc < 2012.5, dl1, dl2)
    raw_strings = [f'<{l:.3f}' if v < l else v for v, l in zip(yc_true, dl)]
    xc = MannKS.prepare_censored_data(raw_strings)
    res_c = quiet(MannKS.decompose, xc, tc, n_harmonics=1, random_state=0)
    res_truth = quiet(MannKS.decompose, yc_true, tc, n_harmonics=1, random_state=0)
    x_half = np.where(xc['censored'], xc['value'] * 0.5, xc['value'])
    res_half = quiet(MannKS.decompose, x_half, tc, n_harmonics=1, random_state=0)
    x_ds_c, _ = res_c.deseasonalized_series()

    md = f"""# Example 38: When did it change? Trend, seasonal cycle and remainder of an irregular record

`MannKS.decompose` splits a time series into three parts you can look at separately:

- **trend**: the slow, possibly curved, change over the years;
- **seasonal**: the pattern that repeats every year;
- **remainder**: what is left (noise and unusual samples).

It is an STL-type decomposition built for monitoring data: **irregular sampling, gaps, and non-detects**.
Section 4 shows why that matters, by comparing it with statsmodels' STL. It complements, and does not
replace, the Seasonal Kendall trend test.

**Data:** total phosphorus in the Patuxent River near Bowie, Maryland (USGS 01594440), {d['date'].dt.year.min()}–{d['date'].dt.year.max()}.
There are {len(d)} samples, but sampling is very uneven: from {per_year.min()} to {per_year.max()} samples a year.

## 1. Load the data

```python
import numpy as np, pandas as pd, MannKS

d = pd.read_csv('patuxent_01594440_phosphorus.csv', parse_dates=['date'])
x = pd.DataFrame({{'value': d['value'],                              # value, or detection limit
                  'censored': d['censored'],                         # True for a non-detect
                  'cen_type': np.where(d['censored'], 'lt', 'not')}})
```

## 2. Decompose and plot

```python
res = MannKS.decompose(x, d['date'])
res.plot(save_path='decomposition.png')
```

![Decomposition](decomposition.png)

From top to bottom:
1. **Data and fit**: the samples, with trend + seasonal over them.
2. **Trend**: the typical level with the seasonal cycle removed.
3. **Seasonal**: the seasonal effect, in % above or below the typical level.
4. **Remainder**: each sample divided by the fit; red crosses are samples set aside as outliers.
5. **Seasonal cycle through the year**.

Concentrations change by factors rather than fixed amounts, so `decompose` fits on the log scale. The plot shows
the results back in mg/L and percent.

## 3. What it shows

**When the change happened.** The typical (median) phosphorus level, from `np.exp(res.trend)`:

| Year | {' | '.join(str(y) for y in years)} |
|---|{'---|' * len(years)}
| Typical TP (mg/L) | {' | '.join(f'{v:.3f}' for v in typical)} |

The largest fall was between about **{fall_from} and {fall_to}: {fall_pct:.0f} %** in five years. After that, the level
changed much less.

The Seasonal Kendall test gives the right direction but compresses this into one number: **{sk_pct:+.1f} % per year**
over the whole record (p = {sk.p:.0e}). The decomposition shows *when* and *how* the change happened:

![Trend vs Seasonal Kendall](trend_vs_seasonal_kendall.png)

**Seasonal cycle.** Phosphorus is highest in **{peak}**, about **{peak_pct:.0f} %** above the typical level, and lowest in
**{low}**.

**Does the seasonal pattern change over the years?** By default `decompose` fits one seasonal shape for the
whole record. `seasonal="time_varying"` lets the shape change, and `seasonal="auto"` tests whether that is needed:

```python
MannKS.decompose(x, d['date'], seasonal='auto').seasonal_constancy_pvalue
```

Here p = {auto.seasonal_constancy_pvalue:.2f}, so one shape is a fair summary (`seasonal_mode_used = '{auto.seasonal_mode_used}'`).
With a time-varying shape the peak-to-low ratio ranges from {ratios.min():.1f}× to {ratios.max():.1f}× across the years
(`res.seasonal_by_year`), but the test does not show that this variation is more than noise.

**Remainder.** {n_out} of {int((~res.censored).sum())} detected samples were set aside as outliers (`res.weights == 0`), so they
do not pull the trend or the seasonal cycle.

## 4. Why not statsmodels' STL?

[STL](https://www.statsmodels.org/devel/examples/notebooks/generated/stl_decomposition.html) (Cleveland et al., 1990) is
the standard seasonal-trend decomposition. It needs **one value per period with no gaps**, so an irregular record must
first be forced onto a monthly grid:

```python
from statsmodels.tsa.seasonal import STL
month = ...                                                       # month index of each sample
monthly = np.log(d['value']).groupby(month).median()              # several samples in a month -> one
monthly = monthly.reindex(all_months).interpolate()               # empty months -> invented values
res_stl = STL(monthly, period=12, robust=True, trend=37, seasonal=999).fit()
```

On this record, **{n_empty} of {n_months} months ({n_empty / n_months:.0%}) have no sample** and must be invented by
interpolation, and **{n_multi} months** have several samples that are reduced to one. Non-detects would also need
a substituted value. `decompose` uses every sample at its own date and needs none of this.

Because most months here do have a sample, the two trends are close on this record. The differences are mainly where
sampling is sparse (around 1978–1980):

![STL vs decompose on the Patuxent record](stl_vs_decompose_patuxent.png)

The trouble starts when sampling is sparser or more uneven. Below is a record with about 4 samples a year, where
the true signal (black) is known. Most months are empty, so STL works from a monthly series that is mostly
interpolation, and its seasonal cycle comes out distorted. Over the whole record the error is {sparse_err[0]:.2f} for STL
and {sparse_err[1]:.2f} for `decompose`:

![STL vs decompose on a sparse record](stl_vs_decompose_sparse.png)

**How much does it matter?** The table uses synthetic records where the true trend and seasonal are known: 25 years,
noise SD 0.3, a nonlinear trend, and 20 replicates per row. STL is given its best settings for this comparison:
a fixed seasonal shape and a 3-year trend window, the same as `decompose`. It is applied to the monthly grid as
above, with non-detects at half the detection limit. The error is the RMSE of trend + seasonal against the truth,
at the sampling dates.

| Sampling | Months with no sample | STL error | `decompose` error | STL error ÷ `decompose` |
|---|---|---|---|---|
{table}

Even with regular monthly sampling, `decompose` is more accurate: a few harmonics pool information across months,
whereas STL estimates each month separately. The gap widens as sampling becomes uneven, because STL loses the
extra samples in busy months, invents values for empty months, and has to substitute values for non-detects.

## 5. Handling non-detects without substitution

The Patuxent record above has only one non-detect, so here is a 15-year irregular record with **{xc['censored'].mean():.0%} non-detects** across two detection limits (`<{dl1:.3f}` early, `<{dl2:.3f}` late), passed via `prepare_censored_data` (requires `pip install "mannks[censored]"`):

```python
x_cens = MannKS.prepare_censored_data(raw_strings)      # e.g. ['<0.214', 0.42, ...]
res_c = MannKS.decompose(x_cens, t_years, n_harmonics=1)
x_ds, t_ds = res_c.deseasonalized_series()              # non-detects stay censored
```

| Estimator | Seasonal peak-to-low ratio | Non-detects preserved in `deseasonalized_series()` |
|---|---:|---|
| Uncensored truth (oracle) | {res_truth.seasonal_amplitude_ratio:.2f}× | — |
| `decompose` (conditional imputation) | {res_c.seasonal_amplitude_ratio:.2f}× | Yes ({int(x_ds_c['censored'].sum())} / {len(x_ds_c)} rows remain `<limit`) |
| Naive DL/2 substitution | {res_half.seasonal_amplitude_ratio:.2f}× | No (replaced by numbers) |

## 6. Next steps

- **Test for a trend:** use `MannKS.seasonal_trend_test(x, d['date'])`, the recommended trend test for seasonal data.
- **Use the deseasonalised series** for analyses without a seasonal version, such as segmented or rolling trends.
  Non-detects stay non-detects:
  ```python
  x_ds, t_ds = res.deseasonalized_series()
  MannKS.segmented_trend_test(x_ds, t_ds)
  ```
- **Uncertainty bands:** `MannKS.decompose(x, d['date'], n_boot=200)`.

Method, references and limitations: [decomposition.md](../../decomposition.md).
"""
    with open(os.path.join(HERE, 'README.md'), 'w') as fh:
        fh.write(md)
    print(md)


if __name__ == '__main__':
    main()
