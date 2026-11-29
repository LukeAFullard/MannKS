# Example 38: Trend, seasonal cycle and residuals of a water-quality record

`decompose` splits a series into three parts you can look at separately:

- **trend**: the slow, possibly curved, change over the years;
- **seasonal**: the repeating pattern within each year;
- **remainder**: what is left (noise, unusual samples).

It works with irregular sampling and with non-detects (`<DL` values). This example uses 50 years of
nitrate data from the Choptank River, Maryland (USGS 01491000): 822 samples, one of which is a non-detect.
Regular sampling starts in 1979; a single earlier sample from 1973 is kept; it is too far from the rest to affect the trend after 1979.

## 1. Load the data

Each row needs a value and whether it is a non-detect. For a non-detect, the value is the detection limit.

```python
import numpy as np, pandas as pd, MannKS

d = pd.read_csv('choptank_01491000_nitrate.csv', parse_dates=['date'])
x = pd.DataFrame({
    'value': d['value'],                                # value, or detection limit
    'censored': d['censored'],                          # True for a non-detect
    'cen_type': np.where(d['censored'], 'lt', 'not'),   # 'lt' = "<DL"
})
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

| Year | 1980 | 1985 | 1990 | 1995 | 2000 | 2005 | 2010 | 2015 | 2020 |
|---|---|---|---|---|---|---|---|---|---|
| Typical nitrate (mg/L) | 0.93 | 0.99 | 1.18 | 1.03 | 1.12 | 1.30 | 1.39 | 1.27 | 1.22 |

The typical level rose from **0.93 mg/L** in 1980 to a high of **1.44 mg/L** around
2007, and was **1.22 mg/L** in 2020 (+30% over 1980–2020).

```python
years = np.arange(1980, 2025, 5) + 0.5
typical = np.exp(np.interp(years, res.t_years, res.trend))
```

**Seasonal cycle.** Nitrate is highest in **January** and lowest in **April**; at its peak it is
**1.53 times** the seasonal low (`res.seasonal_amplitude_ratio`, `res.peak_day_of_year`,
`res.trough_day_of_year`).

**Remainder.** The robust fit set aside **25** of 821 samples as outliers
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
