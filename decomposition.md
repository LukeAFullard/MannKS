# Seasonal–Trend Decomposition (`decompose`)

`MannKS.decompose` is a **robust, censoring-aware harmonic + local-regression decomposition for irregularly sampled data, integrated with MannKS trend tests**. It splits a series into **trend + seasonal + remainder**.

It is **opt-in** and changes no existing MannKS default or result. The **Seasonal Kendall test (`seasonal_trend_test`) remains the recommended trend test for seasonal data.**

- Worked example on a real record: [Example 38](Examples/38_Seasonal_Trend_Decomposition/README.md).
- Validation (pre-registered plan, data and report): [validation/53_Decomposition](validation/53_Decomposition/).

---

## 1. When to use it

Use `decompose` to:
- **describe and visualise seasonality**: amplitude, timing of the peak and trough, and whether the pattern changes over the years;
- **deseasonalise** a series for analyses that have no seasonal version: segmented trends, rolling trends, or a plain Mann-Kendall / Akritas-Theil-Sen trend;
- **check robustness to outliers**: points with zero robustness weight are reported and plotted.

Use **time-varying mode** only when the seasonal pattern is known to change, or when `seasonal="auto"` finds that it does.

For a trend test on seasonal data, keep using the **Seasonal Kendall** test. The trend test on the deseasonalised series (`deseasonalized_trend_test`) is **experimental** until its second validation round passes. Section 7 gives its measured behaviour.

## 2. Installation

Uncensored data need only MannKS's usual dependencies. Censored data (non-detects) need the optional `ndimpute` package:

```bash
pip install "mannks[censored]"
```

## 3. Quick start

```python
import MannKS
x = MannKS.prepare_censored_data(values)       # e.g. [0.8, '<0.5', 1.2, ...]
res = MannKS.decompose(x, t)                   # t: datetimes, or decimal years
res.plot(save_path='decomposition.png')
print(res.seasonal_amplitude_ratio, res.peak_day_of_year)

# Experimental: trend test on the deseasonalised series (non-detects stay censored):
r = MannKS.deseasonalized_trend_test(res, slope_scaling='year')
# equivalent: x_d, t_d = res.deseasonalized_series(); MannKS.trend_test(x_d, t_d, slope_scaling='year')

# Segmented or rolling trends on the deseasonalised series:
x_d, t_d = res.deseasonalized_series()
MannKS.segmented_trend_test(x_d, t_d)
```

## 4. Method

All fitting is on the **transformed scale**: `ln(value)` by default (`transform="log"`), or the values themselves (`transform="none"`).

### 4.1 Time
- Datetimes are converted to decimal years on a uniform axis of 365.2425-day years anchored at 2000-01-01. Calendar fractions, which compress leap years, are not used.
- Numeric `t` is taken as decimal years.

### 4.2 Seasonal component
- The seasonal component is `Σ_k a_k cos(2πkt) + b_k sin(2πkt)` for `k = 1..K`, with no intercept, so it averages to zero over each year.
- **Phase-coverage cap on K:**
  - A phase (time of year) is *supported* when observations from at least `max(2, ceil(0.1·years))` different years fall within ±7.6 days of it.
  - `K_max = clip(floor(1 / (2 · largest gap between supported phases)), 1, 4)`.
  - A single isolated sample cannot lift the cap.
- With `n_harmonics="auto"`, K is chosen by a weighted BIC that counts the trend smoother's degrees of freedom.

### 4.3 Trend component
- The trend is a weighted local-linear regression with a tricube kernel on a **time** window. Its full width is `trend_span_years` (default 3 years).
- Where a window has fewer than 10 points with non-zero weight, fewer than 3 distinct times, or a poorly conditioned design, it is widened in 10 % steps. If that fails at the record span, a local mean is used. Widenings are reported.

### 4.4 Backfitting and robustness
- The trend and seasonal parts are fitted alternately until both stop changing (`backfit_tol`).
- **One shared set of bisquare robustness weights** is computed from the residuals of detected values: `s = 6 · median|r|`, `w = (1 − (r/s)²)²` for `|r| < s`, else 0. They are re-estimated up to `n_outer` times.
- **Censored values are weighted from their limit, never from their imputed value.**
  - A `<DL` value gets weight 0 only when `limit − fit ≤ −s`: its true value is lower still, so it is certainly beyond the cut-off. A `>DL` value gets weight 0 when `limit − fit ≥ s`. Otherwise it keeps weight 1.
  - This stops a non-detect far below the usual level (for example a "<0.05" in a river that normally runs near 1 mg/L, more likely a reporting or laboratory issue) from dragging the fit down.
  - Such values are counted in `diagnostics['n_censored_zero_weight']` and reported in a warning.

### 4.5 Censored values (non-detects)
- Non-detects are **never substituted** (no DL/2).
- On each pass, the censored residuals around the current fit (`limit − (trend + seasonal)`) are imputed with `ndimpute`, using its parametric normal method by default (`censored_method="ros"` is the alternative). The imputations are then put back and the fit repeated, until they stop changing (`impute_tol`).
- Because the imputation follows the fitted trend and seasonal cycle, non-detects concentrated in one season do not flatten the seasonal pattern. Imputing the concentrations directly would.
- Values with zero robustness weight (detected outliers, and non-detects zero-weighted by the limit rule) are left out of the residual-distribution fit.
- **The imputed values are used only to estimate the components.** In `deseasonalized_series()`, a non-detect stays censored, with limit `ln DL − seasonal` (on the original scale, `DL · exp(−seasonal)`). The censored Kendall test and the Akritas-Theil-Sen slope then handle the shifted limits.

### 4.6 Time-varying seasonal mode (`seasonal="time_varying"`)
- The harmonic coefficients are fitted locally with a tricube window of full width `seasonal_window_years` (default 7 years, minimum 3), on a 0.1-year grid.
- A window is widened until phase coverage supports K, the effective sample size is at least `5 · 2K`, and the design is well conditioned. A window widened to the record span is identical to global mode.
- The window actually used is in `diagnostics['seasonal_window_used']`.

### 4.7 Automatic mode (`seasonal="auto"`)
- The statistic is `F = (RSS_global − RSS_time-varying) / RSS_time-varying`.
- It is compared with `n_boot_auto` (default 199) block-bootstrap series generated from the global fit. Time-varying mode is chosen if `p < 0.05`.
- With fewer than 20 replicates, time-varying can never be chosen.
- The cost is about `2 × (n_boot_auto + 1)` fits.

### 4.8 Uncertainty
- `n_boot > 0` gives block-bootstrap bands: pointwise 95 % bands for trend and seasonal, and a simultaneous 95 % band for the trend.
  - Whole blocks of `block_years` (an integer number of years) are resampled and shifted in time, keeping their sampling pattern.
  - Each replicate is refitted with the full pipeline.
  - Non-detects keep their residual-scale limits, and each replicate re-imputes them once at random, so the bands include imputation uncertainty.
- With censored data and `n_boot = 0`, `n_imputations > 0` reports the spread of trend and seasonal over random re-imputations (`*_imputation_sd`). This is a lower bound, because the imputation model's parameters are held fixed.

## 5. API reference

### `decompose(x, t, **options) -> DecompositionResult`

| Argument | Default | Meaning |
|---|---|---|
| `x` | | Values, or the DataFrame from `prepare_censored_data` (`value`, `censored`, `cen_type`). |
| `t` | | Times: datetime-like, or numeric decimal years. |
| `censored_method` | `"parametric"` | `ndimpute` method for residual imputation (`"parametric"` or `"ros"`). |
| `transform` | `"log"` | `"log"` fits `ln(value)`; `"none"` fits values as given. |
| `n_harmonics` | `"auto"` | 1–4, or `"auto"` (phase-coverage cap + BIC). |
| `trend_span_years` | 3.0 | Full width of the trend window (minimum 2). |
| `seasonal` | `"global"` | `"global"`, `"time_varying"` or `"auto"`. |
| `seasonal_window_years` | 7.0 | Full width of the time-varying window (minimum 3). |
| `robust` | `True` | Shared bisquare robustness weights. |
| `n_outer` | 5 | Maximum robustness iterations. |
| `backfit_tol`, `backfit_max_iter` | 1e-8, 50 | Backfitting convergence. |
| `impute_tol`, `impute_max_iter` | 1e-4, 50 | Imputation-loop convergence. |
| `n_boot`, `block_years` | 0, 1 | Bootstrap bands and block length (whole years). |
| `n_boot_auto` | 199 | Bootstrap size for `seasonal="auto"`. |
| `n_imputations` | 0 | Random re-imputations (censored data, `n_boot = 0`). |
| `random_state` | `None` | Seed. `None` uses fresh entropy. The global NumPy random state is never used. |

**Errors** are raised for:
- fewer than 3 years of data, fewer than 24 detected values, or more than 80 % censored;
- values ≤ 0 with `transform="log"`;
- raw `"<DL"` strings (use `prepare_censored_data`);
- invalid options.

### `DecompositionResult`

A namedtuple with methods. Per-observation arrays are in time order, on the transformed scale.

| Field | Meaning |
|---|---|
| `times`, `t_years`, `order` | Original times (sorted), decimal years, and the input positions they came from. |
| `values`, `censored`, `cen_type` | Transformed value or limit, and censoring flags. |
| `trend`, `seasonal`, `remainder`, `weights` | The components and the final robustness weights. |
| `fitted_values` | Converged imputations on censored rows (diagnostic only). |
| `n_harmonics_used`, `K_max`, `seasonal_mode_used`, `seasonal_constancy_pvalue` | Model choices. |
| `seasonal_amplitude`, `seasonal_amplitude_ratio`, `peak_day_of_year`, `trough_day_of_year` | Global-mode descriptors. The ratio is `exp(amplitude)`, i.e. peak ÷ trough on the original scale. |
| `seasonal_by_year` | Time-varying mode: the descriptors per calendar year. |
| `trend_low/high`, `trend_simul_low/high`, `seasonal_low/high` | Bootstrap bands (`n_boot > 0`). |
| `trend_imputation_sd`, `seasonal_imputation_sd` | Re-imputation spread (`n_imputations > 0`). |
| `diagnostics` | Phase coverage, BIC, share of zero weights, lag-1 autocorrelation of the remainder, window widenings, convergence, `ndimpute` details, auto and bootstrap summaries. |
| `warnings`, `analysis_notes` | As elsewhere in MannKS. |

| Method | Meaning |
|---|---|
| `predict(t_new)` | Trend + seasonal on the transformed scale. The trend is interpolated linearly. Outside the data span it returns NaN. |
| `to_dataframe()` | One row per observation. |
| `plot(save_path=None, axes=None)` | Five-panel diagnostic plot. |
| `deseasonalized_series(scale="transformed")` | Returns `(x, t)` in exactly the form MannKS trend functions accept. `scale="original"` back-transforms (log mode only). |

### `deseasonalized_trend_test(res, scale="transformed", **trend_test_kwargs)` (experimental)

Runs `trend_test` on the deseasonalised series.
- **Guards.** It warns, and adds the message to the result's `warnings`, when:
  - more than 30 % of values are censored, or more than 40 % of pairs cannot be ordered after deseasonalising. Use `seasonal_trend_test` instead.
  - |lag-1 autocorrelation of the remainder| exceeds 0.3. Use `autocorr_method="block_bootstrap"`, and note that even corrected tests over-reject under strong autocorrelation.
- `MannKS.decomposition.unorderable_pair_share(x)` reports the share of pairs that cannot be ordered for any censored series.
- With censored data only `sens_slope_method="ats"` (the default) is allowed. The other methods multiply limits by `lt_mult`/`gt_mult`, which is a substitution.
- The Mann-Kendall statistic and p-value are identical on both scales; the slopes are not.
- On the transformed scale with `transform="log"`, the slope is in ln units per time unit. With `slope_scaling="year"` and small slopes, `100 × slope` ≈ % change per year.

## 6. Limitations

- **Smooth seasonal shapes only.** Sinusoidal harmonics (K ≤ 4) cannot follow abrupt seasonal switches such as freeze/thaw or a sudden irrigation season.
- **Bands are incomplete.** Bootstrap bands do not include smoothing bias at the record ends or inside long gaps, and they condition on the chosen K.
- **Simple residual model for non-detects.** The imputation assumes normal, homoscedastic residuals on the transformed scale. A non-detect is down-weighted only when its limit alone places it beyond the outlier cut-off, so a wrong limit closer to the fit is not discounted. `*_imputation_sd` is a lower bound.
- **Effective window can be wider than requested.** The time-varying window can be wider than `seasonal_window_years` where sampling is sparse (see `diagnostics['seasonal_window_used']`), and it is biased toward the interior near the record ends.
- **Cost of censoring.** Censored fits are slower (seconds, not tenths of a second) because each imputation step refits the residual distribution.
- **Deseasonalised trend test is experimental** (section 7). It is conservative and loses power under heavy censoring, and its slope interval under-covers under strong autocorrelation with `yue_wang`.

## 7. Measured behaviour (validation round 1)

From the pre-registered validation in [validation/53_Decomposition](validation/53_Decomposition/) (`03_validation_report.md`, `04_findings.md`). These figures are for the designs tested and are **not** a general validation claim. Round 1 used the decomposition *before* the censored-value limit rule (section 4.4) was added, and round 2 is pending.

**Decomposition accuracy.**
- On 20 synthetic designs with known truth, the error of trend + seasonal was lower than the previous reference method's in 17 of 20. On the censored design it was 47 % lower.
- On 17 real USGS records, held-out prediction error was within 4 % of the reference on 15 records (combined ratio 1.019). Two nitrate records were 22–23 % worse: non-detects far below the fitted level dragged the robust fit. The limit rule above was added for that case and will be checked on new records in round 2.

**Deseasonalised trend test (monthly sampling, 20 years, 500 runs per setting).**

| Setting | Result |
|---|---|
| Independent noise, up to 25 % censored (sparse, storm-burst and winter-sparse sampling, evolving seasonality, t₃ noise, outliers, a detection limit halving mid-record) | False-trend rate 0.03–0.07; 95 % slope-interval coverage 0.93–0.97 |
| 50 % censored | Very conservative (false-trend rate 0.008) with lower power than Seasonal Kendall (0.78 vs 0.95). Use Seasonal Kendall. |
| AR(1) noise, correlation 0.6 at a monthly lag | False-trend rate 0.31 uncorrected and 0.15 with `yue_wang` (coverage 0.85). Seasonal Kendall with `block_bootstrap`: 0.16 (coverage 0.95). |
