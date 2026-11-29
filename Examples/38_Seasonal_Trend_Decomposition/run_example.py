"""
Example 38: see the trend, the seasonal cycle and the residuals of a
water-quality record with MannKS.decompose.

Data: USGS 01491000, Choptank River near Greensboro, MD - nitrate + nitrite
(mg/L as N), 1973-2023, one non-detect.

Writes README.md and decomposition.png in this folder.
"""
import calendar
import os
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')

import MannKS

HERE = os.path.dirname(os.path.abspath(__file__))


def month_name(day_of_year):
    return calendar.month_name[(pd.Timestamp('2001-01-01') + pd.Timedelta(days=day_of_year - 1)).month]


def main():
    # 1. Load the data -------------------------------------------------------
    d = pd.read_csv(os.path.join(HERE, 'choptank_01491000_nitrate.csv'), parse_dates=['date'])
    x = pd.DataFrame({
        'value': d['value'],                                   # value, or detection limit
        'censored': d['censored'],                             # True for a non-detect
        'cen_type': np.where(d['censored'], 'lt', 'not'),      # 'lt' = "<DL"
    })

    # 2. Decompose -------------------------------------------------------------
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        res = MannKS.decompose(x, d['date'], random_state=1)
    res.plot(save_path=os.path.join(HERE, 'decomposition.png'))

    # 3. Read the results ------------------------------------------------------
    # Trend: typical (median) level in each decade, on the concentration scale.
    years = list(range(1980, 2025, 5))
    level = np.exp(np.interp(np.array(years) + 0.5, res.t_years, res.trend))
    change = 100 * (level[-1] / level[0] - 1)
    main_part = res.t_years >= 1979                    # skip the single 1973 sample
    i_hi = np.argmax(np.where(main_part, res.trend, -np.inf))
    hi_year, hi_level = int(res.t_years[i_hi]), float(np.exp(res.trend[i_hi]))
    first_year = int(np.floor(res.t_years[1]))
    # Seasonal cycle
    peak, low, ratio = month_name(res.peak_day_of_year), month_name(res.trough_day_of_year), \
        res.seasonal_amplitude_ratio
    # Residuals: points the robust fit set aside as outliers
    n_out = int(np.sum(res.weights[~res.censored] == 0))

    md = f"""# Example 38: Trend, seasonal cycle and residuals of a water-quality record

`decompose` splits a series into three parts you can look at separately:

- **trend**: the slow, possibly curved, change over the years;
- **seasonal**: the repeating pattern within each year;
- **remainder**: what is left (noise, unusual samples).

It works with irregular sampling and with non-detects (`<DL` values). This example uses 50 years of
nitrate data from the Choptank River, Maryland (USGS 01491000): {len(d)} samples, one of which is a non-detect.
Regular sampling starts in {first_year}; a single earlier sample from 1973 is kept; it is too far from the rest to affect the trend after 1979.

## 1. Load the data

Each row needs a value and whether it is a non-detect. For a non-detect, the value is the detection limit.

```python
import numpy as np, pandas as pd, MannKS

d = pd.read_csv('choptank_01491000_nitrate.csv', parse_dates=['date'])
x = pd.DataFrame({{
    'value': d['value'],                                # value, or detection limit
    'censored': d['censored'],                          # True for a non-detect
    'cen_type': np.where(d['censored'], 'lt', 'not'),   # 'lt' = "<DL"
}})
```

(If your data are strings such as `'<0.05'`, use `x = MannKS.prepare_censored_data(values)` instead.)

## 2. Decompose and plot

```python
res = MannKS.decompose(x, d['date'])
res.plot(save_path='decomposition.png')
```

The defaults suit concentrations: the analysis is done on the log scale, the trend is smoothed over about 3 years,
and the number of seasonal harmonics is chosen automatically.

![Decomposition](decomposition.png)

From top to bottom:
1. **Data and fit**: the samples (the non-detect is the open triangle at its limit) and trend + seasonal.
   Lines are not drawn across gaps of more than a year, such as 1973–1979.
2. **Trend**: the slow change over the years. It follows changes lasting about 3 years or longer; for a smoother,
   longer-term picture use a wider window, e.g. `decompose(x, d['date'], trend_span_years=8)`.
3. **Seasonal**: the same cycle repeated each year.
4. **Remainder**: data minus trend and seasonal; red crosses are samples set aside as outliers.
5. **Seasonal cycle by day of year**: the seasonal pattern on one calendar year.

## 3. Read the results

**Trend.** `res.trend` is on the log scale; `exp(trend)` gives the typical (median) level, with the seasonal cycle
removed:

| Year | {' | '.join(str(y) for y in years)} |
|---|{'---|' * len(years)}
| Typical nitrate (mg/L) | {' | '.join(f'{v:.2f}' for v in level)} |

The typical level rose from **{level[0]:.2f} mg/L** in {years[0]} to a high of **{hi_level:.2f} mg/L** around
{hi_year}, and was **{level[-1]:.2f} mg/L** in {years[-1]} ({change:+.0f}% over {years[0]}–{years[-1]}).

```python
years = np.arange(1980, 2025, 5) + 0.5
typical = np.exp(np.interp(years, res.t_years, res.trend))
```

**Seasonal cycle.** Nitrate is highest in **{peak}** and lowest in **{low}**; at its peak it is
**{ratio:.2f} times** the seasonal low (`res.seasonal_amplitude_ratio`, `res.peak_day_of_year`,
`res.trough_day_of_year`).

**Remainder.** The robust fit set aside **{n_out}** of {int((~res.censored).sum())} samples as outliers
(`res.weights == 0`); they do not distort the trend or the seasonal cycle.

Everything is also available as a table: `res.to_dataframe()`.

## 4. Next steps

- **Test for a trend:** use the Seasonal Kendall test, the recommended trend test for seasonal data:
  `MannKS.seasonal_trend_test(x, d['date'])`.
- **Use the deseasonalised series** in analyses that have no seasonal version, such as segmented or rolling
  trends. Non-detects stay non-detects:

  ```python
  x_ds, t_ds = res.deseasonalized_series()
  MannKS.segmented_trend_test(x_ds, t_ds)
  ```

- **Uncertainty bands:** `MannKS.decompose(x, d['date'], n_boot=200)` adds bootstrap bands to the trend and
  seasonal panels.

See [decomposition.md](../../decomposition.md) for how the method works and its references.
"""
    with open(os.path.join(HERE, 'README.md'), 'w') as fh:
        fh.write(md)
    print(md)


if __name__ == '__main__':
    main()
