# Seasonal–Trend Decomposition (`decompose`)

`MannKS.decompose` splits a time series into three parts you can look at separately:

- **trend**: the slow, possibly curved, change over the years;
- **seasonal**: the pattern that repeats every year;
- **remainder**: what is left over (noise and unusual samples).

It is built for environmental monitoring data: **irregular sampling**, **non-detects** (`<DL` values) and **outliers**.

It is a tool for *seeing* the parts of a record. It complements MannKS's trend tests and does not replace them: the **Seasonal Kendall test (`seasonal_trend_test`) remains the recommended trend test for seasonal data.** The module is opt-in and changes no existing MannKS result.

- Worked examples: [Example 38](Examples/38_Seasonal_Trend_Decomposition/README.md) (irregular river phosphorus record, comparison with STL) and [Example 39](Examples/39_Seasonal_Decomposition_Airline_Passengers/README.md) (monthly airline passengers, missing months).
- Validation: [validation/53_Decomposition/README.md](validation/53_Decomposition/README.md).

---

## 1. Quick start

```python
import MannKS

x = MannKS.prepare_censored_data(values)   # e.g. [0.8, '<0.5', 1.2, ...]; or plain numbers
res = MannKS.decompose(x, dates)           # dates: datetimes, or decimal years
res.plot(save_path='decomposition.png')    # data + fit, trend, seasonal, remainder, seasonal cycle

res.trend, res.seasonal, res.remainder     # the three parts (log scale by default)
res.peak_day_of_year, res.seasonal_amplitude_ratio
res.to_dataframe()                         # everything as a table

x_ds, t_ds = res.deseasonalized_series()   # seasonal removed; non-detects stay non-detects
MannKS.segmented_trend_test(x_ds, t_ds)    # e.g. for analyses without a seasonal version
```

Non-detects need the optional `ndimpute` package: `pip install "mannks[censored]"`.

## 2. Is it any good?

**It recovers nonlinear trends.** The trend is a local (LOWESS-type) smoother, not a straight line. It follows curves, rises and falls, and steps, on time scales of about 3 years or longer (set with `trend_span_years`).

The figure and table below use synthetic records with a *known* true trend: 25 years, about 12 samples a year, noise SD 0.3, 20 replicates each. They are reproduced by `validation/53_Decomposition/trend_recovery.py`.

![Recovering a nonlinear trend](validation/53_Decomposition/figures/nonlinear_trend.png)

| True trend | How far the trend moves | Average trend error (RMSE) |
|---|---|---|
| Rise plus an 11-year cycle | 0.93 | 0.07 |
| Same, plus a faster 4-year cycle | 1.47 | 0.10 |
| A sudden step of +0.6 | 1.53 | 0.08 |
| A 3-year gap in the data | 0.93 | 0.07 |

The trend error is about a quarter of the noise level. The trend rounds off sharp steps and flattens cycles shorter than about 3–4 years; those go partly into the remainder.

**Compared with a simpler decomposition** (fixed four harmonics with LOWESS, and non-detects set to half the detection limit), on synthetic records with a known answer:
- `decompose` was more accurate in 17 of 20 designs.
- It was about twice as accurate when a quarter of the values were non-detects.
- It was about equal on one (an abrupt change in the seasonal pattern), and 8–9 % less accurate on the two it is not built for: very sharply peaked seasonality, and noise that changes with the season.

**Compared with statsmodels' STL.** STL needs one value per month with no gaps, so irregular data must first be put on a monthly grid: several samples in a month become one, empty months are interpolated, and non-detects are substituted. On synthetic records with a known answer, with STL given a fixed seasonal shape and a 3-year trend window like `decompose`:

| Sampling | STL error ÷ `decompose` error |
|---|---|
| Regular monthly | 1.4× |
| Monthly plus storm bursts, or real sampling dates | 2.3–2.4× |
| Random dates, missing winter months, or a 3-year gap | 1.6–2.1× |
| About 4 samples per year | 1.9× |
| 25 % non-detects | 2.3× |

[Example 38](Examples/38_Seasonal_Trend_Decomposition/README.md) shows this in figures.

On 46 real USGS records, held-out prediction error was within about ±4 % of that simpler method on 41 of them. Of the five exceptions:
- two (22–23 % worse) were caused by non-detects far below the fitted level, which the limit rule below now handles;
- the other three are described in section 5.

## 3. How it works (and where it comes from)

`decompose` is **not a new method**. It is an STL-type robust decomposition (Cleveland et al., 1990) adapted to irregularly sampled data, with non-detects handled by Schmee–Hahn-type iterative imputation (Schmee & Hahn, 1979). Each part is standard:

| Part | What it does | Reference |
|---|---|---|
| Overall design | Fit trend and seasonal alternately; one shared set of robustness weights, updated in an outer loop | STL: Cleveland et al. (1990) |
| Trend | Local linear regression with a tricube kernel on a time window (`trend_span_years`, default 3) | LOWESS: Cleveland (1979); Fan & Gijbels (1996) |
| Seasonal | Annual harmonics, `Σ aₖ cos(2πkt) + bₖ sin(2πkt)`, k ≤ 4. These replace STL's month-by-month smoothing, which needs regularly spaced data | Harmonic (Fourier) seasonal terms, as in WRTDS: Hirsch et al. (2010) |
| Alternating fit | Backfitting until both parts stop changing | Hastie & Tibshirani (1990) |
| Outliers | Bisquare weights `(1 − (r/s)²)²` with `s = 6 · median|r|` | Cleveland (1979); Cleveland et al. (1990) |
| Non-detects | Impute each non-detect from the residual distribution around the current fit, refit, and repeat until stable. Imputation is done by `ndimpute` (parametric censored normal, or ROS) | Schmee & Hahn (1979); Helsel (2012) |
| Uncertainty (optional) | Block bootstrap of whole years, refitting the full procedure; residuals corrected for what the smoother removes, with a t-multiplier for the number of blocks | Künsch (1989); Bell & McCaffrey (2002) |

**Practical details.**
- The analysis is on the log scale by default (`transform="log"`), which suits concentrations.
- Datetimes become decimal years on a uniform axis of 365.2425-day years.
- The imputed values for non-detects are used **only** to estimate the trend and seasonal parts. In the deseasonalised series, a non-detect stays a non-detect, with its limit shifted by the seasonal value.

**Two rules specific to this package.**

1. **Number of harmonics limited by seasonal coverage.**
   - Harmonics can only describe times of year that were actually sampled. Fitting four harmonics to data with no winter samples would invent a winter pattern.
   - `decompose` finds the largest gap in the times of year that are sampled in several different years (a single isolated sample does not count). It then allows at most `floor(1 / (2 × gap))` harmonics, up to 4. This is the usual rule that resolving a cycle needs at least two samples per period.
   - Within that limit, the number of harmonics is chosen by BIC.
2. **Down-weighting non-detects from their detection limit only.**
   - A non-detect's true value is unknown, so its imputed value must not decide whether it is an outlier.
   - A non-detect therefore gets weight 0 only when its *limit* already places it beyond the outlier cut-off. For a `<DL` value whose limit is far below the fitted level, the true value is lower still. Otherwise it keeps full weight.
   - This stops, for example, a "<0.05" reported in a river that normally runs near 1 mg/L (more likely a reporting or laboratory issue) from dragging the trend down. Such points are counted in `diagnostics['n_censored_zero_weight']` and reported in a warning.

**Options.**
- **Changing seasonal pattern** (`seasonal="time_varying"`): the harmonic coefficients are re-estimated in a moving window (`seasonal_window_years`, default 7). `seasonal="auto"` tests whether this is needed with a bootstrap test.
- **Bands** (`n_boot`): bootstrap 95 % bands for the trend and seasonal parts. Use 200 or more replicates for reporting.
  - The trend smoother removes most of the year-to-year variation from its own residuals, so resampling them unchanged gives bands that are much too narrow. The residuals are therefore corrected first.
  - In simulations (10- and 20-year records), the nominal 95 % trend band covered the true trend 90–95 % of the time in the middle of the record and 93–98 % at the last sample, and the seasonal band 95–98 %. The simultaneous trend band contained the whole curve in 88–97 % of records. See [the validation](validation/53_Decomposition/README.md#4-bootstrap-bands).
  - The bands do not include smoothing bias, so they can miss sharp turns in the trend.
- **`robust=False`** turns off outlier down-weighting. Use it when large deviations are real signal rather than errors.

## 4. Trend test on the deseasonalised series (experimental)

`MannKS.deseasonalized_trend_test(res)` runs the Mann-Kendall test with the Akritas-Theil-Sen slope on the deseasonalised series. It is **experimental**; Seasonal Kendall is the recommended trend test. Measured behaviour from the pre-registered validation (20-year monthly records, 500 runs per setting):

| Situation | Behaviour |
|---|---|
| Independent noise, up to 25 % non-detects (irregular, sparse or storm sampling, outliers, heavy tails, a detection limit that changes) | Correct: false-trend rate 0.03–0.07, 95 % slope intervals cover 93–97 % |
| 40–50 % non-detects | Too cautious: false-trend rate 0.002–0.03, and it misses some real trends (power 0.82–0.90 vs 0.96–0.97 for Seasonal Kendall). **The function warns and recommends Seasonal Kendall.** |
| Autocorrelated noise (lag-1 correlation 0.45–0.6 at a monthly lag), with `autocorr_method="block_bootstrap"` | False-trend rate 0.08–0.09, interval coverage 0.92–0.93. Seasonal Kendall with block bootstrap: 0.12–0.15. **The function warns and recommends `block_bootstrap`** when the remainder is autocorrelated. |

With non-detects, only `sens_slope_method="ats"` (the default) is allowed. The other options substitute multiples of the detection limit.

## 5. Limitations

- **Smooth seasonal shapes only.** Up to four harmonics cannot follow abrupt seasonal switches, such as freeze/thaw or a sharply peaked season.
- **Very uneven sampling density.** The trend window has a fixed width in time. Where sampling density varies a lot (for example, 2 samples in one year and 40 in another), a nearest-neighbour smoother can follow fast changes better. Lees Ferry nitrate below Glen Canyon Dam was 13 % less accurate.
- **Robustness is a trade-off.** Down-weighting outliers helps when they are errors, which was a large gain on synthetic records. It costs accuracy when large deviations are real and recurring: two real records were 7–9 % less accurate. Use `robust=False` there.
- **Record ends and long gaps.** The trend is less certain at the ends of the record and across long gaps, and the bootstrap bands do not include this smoothing bias.
- **Non-detect model.** The imputation assumes normal, constant-variance residuals on the log scale. A wrong detection limit that is close to the fitted level is not down-weighted.
- **Speed.** Records with non-detects take seconds, not tenths of a second, because each imputation step refits the residual model.

## 6. API reference

### `decompose(x, t, **options) -> DecompositionResult`

| Argument | Default | Meaning |
|---|---|---|
| `x` | | Values, or the DataFrame from `prepare_censored_data` (`value`, `censored`, `cen_type`). |
| `t` | | Times: datetime-like, or numeric decimal years. |
| `censored_method` | `"parametric"` | `ndimpute` method for residual imputation (`"parametric"` or `"ros"`). |
| `transform` | `"log"` | `"log"` fits `ln(value)`; `"none"` fits values as given. |
| `n_harmonics` | `"auto"` | 1–4, or `"auto"` (coverage limit + BIC). |
| `trend_span_years` | 3.0 | Full width of the trend window (minimum 2). Larger means a smoother trend. |
| `seasonal` | `"global"` | `"global"`, `"time_varying"` or `"auto"`. |
| `seasonal_window_years` | 7.0 | Full width of the time-varying window (minimum 3). |
| `robust` | `True` | Shared outlier-resistant weights. |
| `n_outer` | 5 | Maximum robustness iterations. |
| `backfit_tol`, `backfit_max_iter` | 1e-8, 50 | Relative backfitting tolerance (scaled by data spread) and iteration cap. |
| `impute_tol`, `impute_max_iter` | 1e-4, 50 | Relative imputation-loop tolerance (scaled by data spread) and iteration cap. |
| `n_boot`, `block_years` | 0, 1 | Bootstrap bands (0 or ≥ 2) and block length (whole years). |
| `n_boot_auto` | 199 | Bootstrap size for `seasonal="auto"` (at least 20 is needed to ever choose time-varying). |
| `n_imputations` | 0 | Random re-imputations of non-detects (0 or ≥ 2, when `n_boot = 0`); a lower bound on imputation uncertainty. |
| `random_state` | `None` | Seed. `None` uses fresh entropy. The global NumPy random state is never used. |

**Errors** are raised for:
- fewer than 3 years of data, fewer than 24 detected values, or more than 80 % non-detects;
- values ≤ 0 with `transform="log"`;
- raw `"<DL"` strings (use `prepare_censored_data`);
- invalid options.

### `DecompositionResult`

A namedtuple with methods. Per-observation arrays are in time order, on the transformed (log) scale.

| Field | Meaning |
|---|---|
| `times`, `t_years`, `order` | Original times (sorted), decimal years, and the input positions they came from. |
| `values`, `censored`, `cen_type` | Transformed value or limit, and non-detect flags. |
| `trend`, `seasonal`, `remainder`, `weights` | The three parts and the final robustness weights (0 = set aside as an outlier). |
| `imputed_values` | Converged conditional imputations on non-detect rows, NaN on detected rows (diagnostic only). |
| `transform`, `n_harmonics_used`, `K_max`, `seasonal_mode_used`, `seasonal_constancy_pvalue` | Transform and model choices. |
| `coefficients` | Fitted harmonic coefficients (1-D array in global mode; `{'grid', 'coef'}` dict in time-varying mode). |
| `seasonal_amplitude`, `seasonal_amplitude_ratio`, `peak_day_of_year`, `trough_day_of_year` | Seasonal summary (global mode). The ratio is peak ÷ low on the original scale. |
| `seasonal_by_year` | Time-varying mode: the seasonal summary per calendar year. |
| `trend_low/high`, `trend_simul_low/high`, `seasonal_low/high` | Bootstrap 95 % bands (`n_boot >= 2`), centred on the estimate. |
| `trend_imputation_sd`, `seasonal_imputation_sd` | Spread over re-imputations (`n_imputations >= 2`). |
| `diagnostics` | Seasonal coverage, BIC, outlier counts, remainder autocorrelation, window widenings, convergence, `ndimpute` details, bootstrap summaries. |
| `warnings`, `analysis_notes`, `settings` | Warnings, analysis notes, and resolved fitting settings. |

| Method | Meaning |
|---|---|
| `predict(t_new)` | Trend + seasonal on the transformed scale. Outside the data span it returns NaN. |
| `to_dataframe()` | One row per observation. |
| `plot(save_path=None, axes=None, scale=None)` | Five-panel plot, also available as `MannKS.plot_decomposition`. With `transform="log"` it is in the data's units by default: levels on a log axis, seasonal as % above/below typical, remainder as data ÷ fit. `scale="transformed"` shows log units. |
| `deseasonalized_series(scale="transformed")` | Returns `(x, t)` in exactly the form MannKS trend functions accept. `scale="original"` back-transforms (log mode only). |

### `deseasonalized_trend_test(res, scale="transformed", **trend_test_kwargs)` (experimental)

Runs `trend_test` on `res.deseasonalized_series(scale)`.
- It warns, and adds the message to the result's `warnings`, as described in section 4.
- `MannKS.decomposition.unorderable_pair_share(x)` reports the share of pairs that non-detects make impossible to order.
- The Mann-Kendall p-value is the same on both scales; the slope is not.
- On the log scale with `slope_scaling="year"`, `100 × slope` ≈ % change per year.

## References

- Bell, R. M. & McCaffrey, D. F. (2002). Bias reduction in standard errors for linear regression with multi-stage samples. *Survey Methodology*, 28(2), 169–181.
- Cleveland, R. B., Cleveland, W. S., McRae, J. E. & Terpenning, I. (1990). STL: A seasonal-trend decomposition procedure based on loess. *Journal of Official Statistics*, 6(1), 3–73.
- Cleveland, W. S. (1979). Robust locally weighted regression and smoothing scatterplots. *Journal of the American Statistical Association*, 74(368), 829–836.
- Fan, J. & Gijbels, I. (1996). *Local Polynomial Modelling and Its Applications*. Chapman & Hall.
- Hastie, T. & Tibshirani, R. (1990). *Generalized Additive Models*. Chapman & Hall.
- Helsel, D. R. (2012). *Statistics for Censored Environmental Data Using Minitab and R* (2nd ed.). Wiley.
- Hirsch, R. M., Moyer, D. L. & Archfield, S. A. (2010). Weighted Regressions on Time, Discharge, and Season (WRTDS), with an application to Chesapeake Bay river inputs. *Journal of the American Water Resources Association*, 46(5), 857–880.
- Künsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. *The Annals of Statistics*, 17(3), 1217–1241.
- Schmee, J. & Hahn, G. J. (1979). A simple method for regression analysis with censored data. *Technometrics*, 21(4), 417–432.
