# Example 38: Seasonal-trend decomposition of a real water-quality record

`decompose` splits an irregularly sampled series into **trend + seasonal + remainder**. It is a robust, censoring-aware harmonic + local-regression decomposition: annual harmonics for the seasonal part, a robust local-linear smoother with a time-based window for the trend, and backfitting with one shared set of robustness weights. Non-detects are imputed from residuals around the fitted model (with the optional `ndimpute` package) only to estimate the components; they **stay censored** in the deseasonalised series.

It is opt-in. The **Seasonal Kendall test remains the recommended trend test for seasonal data**. Use `decompose` to describe and visualise seasonality, to deseasonalise a series for segmented or rolling analyses, and to check robustness to outliers. See [decomposition.md](../../decomposition.md).

## Data

USGS 01491000, Choptank River near Greensboro, MD: nitrate + nitrite (mg/L as N), from the Water Quality Portal snapshot used in `validation/53_Decomposition`.

## Code

```python
import numpy as np, pandas as pd, MannKS
d = pd.read_csv('choptank_01491000_nitrate.csv', parse_dates=['date'])
x = pd.DataFrame({'value': d['value'], 'censored': d['censored'],
                  'cen_type': np.where(d['censored'], 'lt', 'not')})
res = MannKS.decompose(x, d['date'], random_state=1)   # transform='log' by default
res.plot(save_path='decomposition.png')

# Trend test on the deseasonalised series (censored values stay censored):
ds = MannKS.deseasonalized_trend_test(res, slope_scaling='year')   # experimental
# ...equivalent to:
# xd, td = res.deseasonalized_series(); MannKS.trend_test(xd, td, slope_scaling="year")
```

## Seasonal description

| Quantity | Value |
|---|---|
| Observations | 822 (1 censored) |
| Record | 1973-06-04 to 2023-09-25 (50.3 years) |
| Harmonics used (K) / phase-coverage cap | 4 / 4 |
| Seasonal amplitude (max − min, ln units) | 0.428 |
| Seasonal ratio, peak ÷ trough | 1.53 |
| Seasonal peak / trough (day of year) | 15 / 116 |
| Share of zero robustness weights | 3.0% |
| Lag-1 autocorrelation of the remainder | 0.18 |

![Decomposition](decomposition.png)

The panels show the data with the fitted trend + seasonal (censored values as open triangles at their detection limit), the trend, the seasonal component, the remainder (points with zero robustness weight marked), and the seasonal cycle by day of year.

## Trend tests side by side

`deseasonalized_trend_test` is **experimental**; Seasonal Kendall is the recommended test. Both are run on ln(concentration), so the slope is in ln units per year (100 × slope ≈ % per year).

| Test | Trend | p | Slope (ln units / yr) | 95% CI |
|---|---|---|---|---|
| Seasonal Kendall (monthly seasons, ln data) | increasing | 1.2e-13 | 0.0060 | [0.0043, 0.0076] |
| Mann-Kendall + ATS on deseasonalised series | increasing | 2.9e-15 | 0.0063 | [0.0048, 0.0078] |

`slope_scaling="year"` uses 365.25-day years. The deseasonalised test uses all observations, whereas Seasonal Kendall compares values only within the same month.

## Warnings and notes from `decompose`

- 1 censored value(s) have a detection limit so far from the fitted level that the limit alone places them beyond the outlier cut-off; they were given zero weight (possible reporting or laboratory errors).
- The trend window was widened at 1 observation time(s) to meet the minimum-support rules.
- ndimpute issued 1 warning(s) during imputation; see diagnostics['ndimpute']['warnings'].
- note: robustness weights still changing after n_outer iterations

## Notes

- With `seasonal="time_varying"` the harmonic coefficients may change over the record (window `seasonal_window_years`, default 7). Use it only when the seasonal pattern is known or tested (`seasonal="auto"`) to change.
- `n_boot > 0` adds block-bootstrap bands for trend and seasonal. They do not include smoothing bias at the record ends or inside long gaps.
- If the remainder is autocorrelated, use `autocorr_method="block_bootstrap"` in the trend test. Even corrected tests over-reject under strong autocorrelation.
- With heavy censoring (more than about 30 %), use Seasonal Kendall: the deseasonalised test becomes conservative because the shifted detection limits overlap the detected values.
