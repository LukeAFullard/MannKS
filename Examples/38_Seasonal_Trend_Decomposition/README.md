# Example 38: When did it change? Trend, seasonal cycle and remainder of an irregular record

`MannKS.decompose` splits a time series into three parts you can look at separately:

- **trend**: the slow, possibly curved, change over the years;
- **seasonal**: the pattern that repeats every year;
- **remainder**: what is left (noise and unusual samples).

It is an STL-type decomposition built for monitoring data: **irregular sampling, gaps, and non-detects**.
Section 4 shows why that matters, by comparing it with statsmodels' STL. It complements, and does not
replace, the Seasonal Kendall trend test.

**Data:** total phosphorus in the Patuxent River near Bowie, Maryland (USGS 01594440), 1978–2023.
There are 1033 samples, but sampling is very uneven: from 4 to 66 samples a year.

## 1. Load the data

```python
import numpy as np, pandas as pd, MannKS

d = pd.read_csv('patuxent_01594440_phosphorus.csv', parse_dates=['date'])
x = pd.DataFrame({'value': d['value'],                              # value, or detection limit
                  'censored': d['censored'],                         # True for a non-detect
                  'cen_type': np.where(d['censored'], 'lt', 'not')})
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

| Year | 1980 | 1985 | 1990 | 1995 | 2000 | 2005 | 2010 | 2015 | 2020 |
|---|---|---|---|---|---|---|---|---|---|
| Typical TP (mg/L) | 0.608 | 0.490 | 0.127 | 0.108 | 0.126 | 0.082 | 0.113 | 0.092 | 0.081 |

The largest fall was between about **1985 and 1990: 75 %** in five years. After that, the level
changed much less.

The Seasonal Kendall test gives the right direction but compresses this into one number: **-3.5 % per year**
over the whole record (p = 2e-75). The decomposition shows *when* and *how* the change happened:

![Trend vs Seasonal Kendall](trend_vs_seasonal_kendall.png)

**Seasonal cycle.** Phosphorus is highest in **August**, about **38 %** above the typical level, and lowest in
**February**.

**Does the seasonal pattern change over the years?** By default `decompose` fits one seasonal shape for the
whole record. `seasonal="time_varying"` lets the shape change, and `seasonal="auto"` tests whether that is needed:

```python
MannKS.decompose(x, d['date'], seasonal='auto').seasonal_constancy_pvalue
```

Here p = 0.09, so one shape is a fair summary (`seasonal_mode_used = 'global'`).
With a time-varying shape the peak-to-low ratio ranges from 1.6× to 3.0× across the years
(`res.seasonal_by_year`), but the test does not show that this variation is more than noise.

**Remainder.** 2 of 1032 detected samples were set aside as outliers (`res.weights == 0`), so they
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

On this record, **75 of 549 months (14%) have no sample** and must be invented by
interpolation, and **258 months** have several samples that are reduced to one. Non-detects would also need
a substituted value. `decompose` uses every sample at its own date and needs none of this.

Because most months here do have a sample, the two trends are close on this record. The differences are mainly where
sampling is sparse (around 1978–1980):

![STL vs decompose on the Patuxent record](stl_vs_decompose_patuxent.png)

The trouble starts when sampling is sparser or more uneven. Below is a record with about 4 samples a year, where
the true signal (black) is known. Most months are empty, so STL works from a monthly series that is mostly
interpolation, and its seasonal cycle comes out distorted. Over the whole record the error is 0.22 for STL
and 0.11 for `decompose`:

![STL vs decompose on a sparse record](stl_vs_decompose_sparse.png)

**How much does it matter?** The table uses synthetic records where the true trend and seasonal are known: 25 years,
noise SD 0.3, a nonlinear trend, and 20 replicates per row. STL is given its best settings for this comparison:
a fixed seasonal shape and a 3-year trend window, the same as `decompose`. It is applied to the monthly grid as
above, with non-detects at half the detection limit. The error is the RMSE of trend + seasonal against the truth,
at the sampling dates.

| Sampling | Months with no sample | STL error | `decompose` error | STL error ÷ `decompose` |
|---|---|---|---|---|
| Regular monthly sampling (STL's home ground) | 0% | 0.109 | 0.076 | 1.4× |
| Monthly plus storm bursts | 0% | 0.099 | 0.042 | 2.3× |
| Real sampling dates (USGS 01646580) | 6% | 0.114 | 0.048 | 2.4× |
| Random dates, about 12 per year | 37% | 0.137 | 0.077 | 1.8× |
| Winter months mostly missing | 18% | 0.135 | 0.085 | 1.6× |
| A 3-year gap | 44% | 0.164 | 0.080 | 2.1× |
| Sparse: about 4 random samples per year | 71% | 0.263 | 0.135 | 1.9× |
| 25 % non-detects | 36% | 0.183 | 0.078 | 2.3× |

Even with regular monthly sampling, `decompose` is more accurate: a few harmonics pool information across months,
whereas STL estimates each month separately. The gap widens as sampling becomes uneven, because STL loses the
extra samples in busy months, invents values for empty months, and has to substitute values for non-detects.

## 5. Handling non-detects without substitution

The Patuxent record above has only one non-detect, so here is a 15-year irregular record with **24% non-detects** across two detection limits (`<0.224` early, `<0.255` late), passed via `prepare_censored_data` (requires `pip install "mannks[censored]"`):

```python
x_cens = MannKS.prepare_censored_data(raw_strings)      # e.g. ['<0.214', 0.42, ...]
res_c = MannKS.decompose(x_cens, t_years, n_harmonics=1)
x_ds, t_ds = res_c.deseasonalized_series()              # non-detects stay censored
```

| Estimator | Seasonal peak-to-low ratio | Non-detects preserved in `deseasonalized_series()` |
|---|---:|---|
| Uncensored truth (oracle) | 3.91× | — |
| `decompose` (conditional imputation) | 4.09× | Yes (44 / 180 rows remain `<limit`) |
| Naive DL/2 substitution | 5.81× | No (replaced by numbers) |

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
