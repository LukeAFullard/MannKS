# Example 39: Seasonal decomposition beyond water quality (airline passengers)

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

- **Trend:** traffic grew **4.0×** over the 12 years, from about 124 to about 497
  thousand passengers a month once the seasonal cycle is removed.
- **Seasonal cycle:** the peak is around **19 July**, about **26 %** above the trend,
  and the low is around **13 November**, about **18 %** below it. Because the analysis is on the
  log scale, the same percentages apply in 1949 and 1960, while the swing in passenger numbers grows with the trend.

## 3. Same answer as statsmodels' STL on complete monthly data

With regular, complete monthly data, statsmodels'
[STL](https://www.statsmodels.org/devel/examples/notebooks/generated/stl_decomposition.html) is the standard tool.
`decompose` agrees with it: the two trends differ by about 0.6 % on average (RMS), and the seasonal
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
| 20% of months missing at random (50 random patterns) | 2.2 % | 0.8 % |
| 40% of months missing at random (50 random patterns) | 4.4 % | 1.4 % |
| 60% of months missing at random (50 random patterns) | 6.7 % | 2.4 % |
| All of 1954 missing | 0.5 % | 0.4 % |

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
