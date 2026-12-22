# Validation: Seasonal–Trend Decomposition (`MannKS.decompose`)

This directory contains the final validation summary, figures, and simulation scripts for `MannKS.decompose` and the experimental `MannKS.deseasonalized_trend_test`.

Two pre-registered validation rounds were conducted on real USGS Water Quality Portal records (nitrate+nitrite `00631` and total phosphorus `00665`, ≥ 300 samples over ≥ 15 years) and 20 synthetic designs (`designs_v3.py`, D01–D20) with known true trend and seasonal components:

- **Round 1:** 17 real USGS records (20 held-out splits each), 20 synthetic designs (100 replicates each), and 16 Monte Carlo trend-inference cells (7,300 runs total, 0 exceptions). Round 1 exposed three failure modes:
  1. Anomalous non-detects far below the fitted level kept weight 1 and pulled down the robust fit on two real records (`R = 1.216`, `1.233`).
  2. At 50% censoring, `deseasonalized_trend_test` became conservative and lost power relative to Seasonal Kendall because shifted detection limits overlapped detected values.
  3. Under strong AR(1) autocorrelation ($\rho = 0.6$ at a monthly lag), `autocorr_method='yue_wang'` under-covered (`0.846`).
- **Round 2 (post-fix verification on completely new sites and seeds):** Tested the three responses — limit-based robustness weights for non-detects, censoring/autocorrelation guards in `deseasonalized_trend_test`, and switching the autocorrelation recommendation to `autocorr_method='block_bootstrap'` — on **29 new USGS records from 15 new sites**, D01–D20 with fresh seeds, and 6 new Part B cells (3,000 runs, 0 exceptions).

---

## 1. Nonlinear Trend Recovery

Synthetic records with known true trends (25 years, ~12 samples/year, noise SD 0.3, 20 replicates each), reproduced by `trend_recovery.py`:

![Recovering a nonlinear trend](figures/nonlinear_trend.png)

| True trend | Trend range | Average trend RMSE |
|---|---:|---:|
| Rise plus an 11-year cycle | 0.93 | 0.07 |
| Same, plus a faster 4-year cycle | 1.47 | 0.10 |
| Sudden step of +0.6 | 1.53 | 0.08 |
| 3-year gap in the data | 0.93 | 0.07 |

---

## 2. Decomposition Accuracy (Part A)

Compared against a reference harmonic + nearest-neighbour LOWESS smoother (fixed $K = 4$, non-detects substituted at $\text{DL}/2$). $R = \text{RMSE}_{\text{decompose}} / \text{RMSE}_{\text{ref}}$ ($R < 1$ favours `decompose`).

### Real USGS Records (46 records across Rounds 1 & 2)

- **Round 1 (17 records, before limit-based censored weights):** geometric mean $R = 1.041$, max $1.233$. Excluding the two records pulled down by extreme non-detects (`01668000_00631` at `1.216`, `05465500_00631` at `1.233`), the remaining 15 records had geometric mean $R = 1.019$ (max $1.039$).
- **Round 2 (29 new records from 15 sites, with limit-based censored weights):** geometric mean $R = 1.017$ (passes $\le 1.02$), max $R = 1.126$ (fails strict $\le 1.05$ on 3 records), 0 exceptions.

| Round 2 exception | Censored | Zero-weighted non-detects | $R$ (default) | $R$ (`robust=False`) | Primary cause |
|---|---:|---:|---:|---:|---|
| `09380000` nitrate (Colorado R. at Lees Ferry) | 0.0% | 0 | 1.126 | 1.126 | Fixed time window vs density-adaptive LOWESS under 2–41 samples/yr below Glen Canyon Dam |
| `01631000` nitrate (Shenandoah R. at Front Royal) | 1.1% | 3 | 1.091 | 1.039 | Robust down-weighting of recurring real low-flow deviations under an RMSE score |
| `09380000` phosphorus (Colorado R. at Lees Ferry) | 42.2% | 0 | 1.071 | 0.976 | Robust down-weighting of recurring real deviations under an RMSE score |

Across the other 26 Round 2 records, $R$ ranged from `0.976` to `1.038`.

![Part A Round 1](figures/part_a_real_round1.png)

![Part A Round 2](figures/part_a_real_round2.png)

### Synthetic Designs D01–D20 (known truth, 100 replicates each)

`decompose` beat the reference ($R < 1$) on **17 of 20 designs** in both Round 1 (geometric mean $R = 0.914$) and Round 2 (new seeds), with 0 exceptions and no design exceeding $R = 1.10$:

- Largest gains: **D18 (25% censoring)** $R = 0.52$ (~2× lower error than $\text{DL}/2$ substitution), **D14 ($t_3$ heavy-tailed noise)** $R = 0.76\text{–}0.80$, **D15 (10% outliers)** $R = 0.85\text{–}0.87$, **D20 (sparse + step + $t_3$)** $R = 0.79\text{–}0.83$.
- Equal: **D11 (abrupt seasonal change)** $R = 1.003\text{–}1.005$.
- Slightly higher error (~8–9%): **D10 (sharply peaked von Mises seasonality, $K \le 4$ cannot follow sharp peaks)** $R = 1.08\text{–}1.09$, and **D17 (strongly seasonal heteroscedastic noise)** $R = 1.09$.

---

## 3. Deseasonalised Trend Test (Part B — Experimental)

20-year monthly records, 500 runs per cell ($\alpha = 0.05$; $\beta = 0$ for size, $\beta = 0.025\text{ ln/yr}$ for power). Compared `deseasonalized_trend_test` (**D**) against `seasonal_trend_test` (**SK**).

### Round 1 Core Cells (Independent Noise, Outliers, Censoring, Auto Mode)

| Cell | Setting | D rejection | SK rejection | D 95% CI coverage | SK 95% CI coverage |
|---|---|---:|---:|---:|---:|
| B01 | Base ($\beta = 0$) | 0.060 | 0.054 | 0.940 | 0.946 |
| B02 | Sparse (4/yr) | 0.066 | 0.050 | 0.934 | 0.950 |
| B03 | Storm bursts | 0.068 | 0.066 | 0.932 | 0.934 |
| B04 | Winter-sparse | 0.062 | 0.058 | 0.938 | 0.942 |
| B05 | Evolving seasonality | 0.058 | 0.044 | 0.942 | 0.956 |
| B06 | $t_3$ heavy-tailed noise | 0.042 | 0.040 | 0.958 | 0.960 |
| B07 | 10% outliers | 0.052 | 0.046 | 0.948 | 0.954 |
| B09 | 25% censored | 0.030 | 0.038 | 0.970 | 0.962 |
| B11 | Detection-limit change (25% cens.) | 0.030 | 0.050 | 0.970 | 0.950 |
| B12 | Base, trend ($\beta = 0.025$) | 0.998 | 0.996 | 0.940 | 0.952 |
| B13 | 25% censored, trend | 0.974 | 0.976 | 0.972 | 0.954 |

- **Auto seasonal constancy test:** chose `time_varying` in **2.0%** of 200 constant-seasonality runs (B15, target $\le 10\%$) and **42.0%** of 100 evolving-seasonality runs (B16), with 0 failed bootstrap replicates.

![Part B rejection and coverage](figures/part_b.png)

### Round 2 Guard & Autocorrelation Cells (All Part B Criteria Passed)

| Cell | Setting | Guard fired (cens / ACF) | D rejection | SK rejection | D coverage | SK coverage |
|---|---|---:|---:|---:|---:|---:|
| C1 | 50% censored ($\beta = 0$) | 100% / 0% | 0.002 | 0.070 | 0.998 | 0.926 |
| C2 | 50% censored ($\beta = 0.025$) | 100% / 0% | 0.816 | 0.958 | 0.994 | 0.972 |
| C3 | 40% censored ($\beta = 0$) | 100% / 0% | 0.028 | 0.076 | 0.972 | 0.924 |
| C4 | 40% censored ($\beta = 0.025$) | 100% / 0% | 0.898 | 0.974 | 0.982 | 0.944 |
| C5 | AR(1) $\rho = 0.6$, `block_bootstrap` | 0% / 100% | 0.092 | 0.150* | 0.918 | 0.940* |
| C6 | AR(1) $\rho = 0.45$, `block_bootstrap` | 0% / 74% | 0.082 | 0.120* | 0.928 | 0.970* |

*\*SK with `block_bootstrap` evaluated on the first 100 runs of C5–C6. For comparison, `yue_wang` on D gave rejection/coverage `0.168 / 0.832` (C5) and `0.120 / 0.880` (C6).*

---

## 4. Bootstrap Bands

The nominal 95% bands from `n_boot` were not validated for 0.8.0, and were much too narrow. The trend smoother removes most of the year-to-year variation from its own residuals, so resampling those residuals in 1-year blocks understated the trend's uncertainty by roughly 40%. The residuals are now corrected before resampling (`_decompose.residual_correction`), and a t-multiplier allows for the number of blocks.

Coverage and half-width before → after, on identical synthetic records (noise SD 0.3, about 12 samples a year, 60 records per row, 79 replicates; ρ is the noise correlation at one month). *Needed* is 1.96 × the actual SD of the estimate. Reproduce with `band_coverage.py`.

| Record | Trend, middle 60% | Trend, last sample | Trend, whole curve (simultaneous) | Seasonal | Half-width, middle (needed) | Half-width, last sample (needed) |
|---|---|---|---|---|---|---|
| Straight, ρ = 0, 10 yr | 0.81 → 0.95 | 0.90 → 0.93 | 0.55 → 0.88 | 0.88 → 0.98 | 0.07 → 0.13 (0.12) | 0.22 → 0.37 (0.32) |
| Straight, ρ = 0.4, 10 yr | 0.75 → 0.92 | 0.92 → 0.97 | 0.45 → 0.88 | 0.88 → 0.97 | 0.10 → 0.18 (0.18) | 0.29 → 0.49 (0.45) |
| Fall then level, ρ = 0, 10 yr | 0.51 → 0.91 | 0.88 → 0.97 | 0.63 → 0.97 | 0.87 → 0.98 | 0.08 → 0.16 (0.12) | 0.25 → 0.42 (0.32) |
| Curved, ρ = 0.4, 10 yr | 0.71 → 0.92 | 0.82 → 0.97 | 0.55 → 0.97 | 0.88 → 0.97 | 0.10 → 0.19 (0.18) | 0.30 → 0.51 (0.45) |
| Curved, ρ = 0.4, 20 yr, random dates | 0.71 → 0.90 | 0.83 → 0.93 | 0.42 → 0.88 | 0.88 → 0.95 | 0.11 → 0.19 (0.20) | 0.34 → 0.47 (0.53) |
| Straight, ρ = 0, 10 yr, 2-year gap | 0.84 → 0.93 | 0.92 → 0.98 | 0.73 → 0.97 | 0.84 → 0.96 | 0.11 → 0.18 (0.18) | 0.23 → 0.38 (0.30) |
| Straight, ρ = 0, 10 yr, time-varying seasonal | 0.81 → 0.95 | 0.83 → 0.93 | 0.55 → 0.90 | 0.89 → 0.97 | 0.07 → 0.13 (0.12) | 0.22 → 0.38 (0.35) |

With 25% non-detects (straight trend, ρ = 0, 10 yr; 24 records, 39 replicates, corrected bands only): trend 0.95 (middle), 0.96 (last sample), 0.96 (whole curve); seasonal 0.98; half-widths 0.15 (needed 0.12) and 0.46 (needed 0.40).

The standard error of a coverage near 0.95 is about 0.03 for the last-sample and whole-curve columns. The bands do not include smoothing bias, which is why coverage is slightly low where the trend bends.

---

## 5. Files in This Directory

The full pre-registered record (plans, raw WQP snapshots with SHA-256 hashes, per-run results and findings) was removed from this folder to keep the repository small. It is preserved in the git history: Round 1 plan `95f820b`, Round 1 results `02a1724`, Round 2 plan `35352e8`, Round 2 data and harness `bad267d`, Round 2 results `9c0238d`.

- `README.md`: This final validation summary.
- `figures/`: Final validation plots (`nonlinear_trend.png`, `part_a_real_round1.png`, `part_a_real_round2.png`, `part_b.png`).
- `designs_v3.py`: Synthetic benchmark designs D01–D20 and reference harmonic+LOWESS fitter.
- `trend_recovery.py`: Reproduces the nonlinear trend recovery table and `figures/nonlinear_trend.png`.
- `band_coverage.py`: Coverage and width of the bootstrap bands (section 4).
- `run_part_a.py`, `run_part_b.py`: Benchmark harnesses for Part A (synthetic & real splits) and Part B (Monte Carlo inference).
- `data/wq_panel/`: Two cleaned USGS sampling-time templates (`01646580_00631.csv`, `05465500_00631.csv`) used by designs D07 and D08 in `designs_v3.py`.
