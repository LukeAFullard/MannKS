# Decomposition validation, round 2: pre-registered plan

- **Purpose:** test the changes approved after round 1 (`../04_findings.md`) on **new** data:
  - the limit-based robustness weights for non-detects (Failure 1);
  - the guards in `deseasonalized_trend_test` (Failure 2);
  - `block_bootstrap` as the autocorrelation correction for the deseasonalised test (Failure 3).
- **Commit order:**
  1. This file, with the candidate site list and selection rule, is committed and pushed **before any round-2 data is downloaded**.
  2. The raw snapshot (with SHA-256 hashes), the cleaned records and the harness are committed **before any analysis is run**.
  3. The full run is done once. Every result is reported. Work stops on any failure. Nothing is tuned.
- **Code:** MannKS at the commit that adds the round-2 harness, which includes `d1ddf6e` (limit rule and guards). `ndimpute` 0.1.1, statsmodels 0.15.0 (reference only).

## Part A: decomposition accuracy on NEW real records

### A.1 Candidate sites (fixed before download; none was used in round 1)

| # | USGS site | Name |
|---|---|---|
| 1 | 01631000 | Shenandoah River at Front Royal, VA |
| 2 | 01673000 | Pamunkey River near Hanover, VA |
| 3 | 01674500 | Mattaponi River near Beulahville, VA |
| 4 | 02041650 | Appomattox River at Matoaca, VA |
| 5 | 01576000 | Susquehanna River at Marietta, PA |
| 6 | 01463500 | Delaware River at Trenton, NJ |
| 7 | 01357500 | Mohawk River at Cohoes, NY |
| 8 | 01184000 | Connecticut River at Thompsonville, CT |
| 9 | 02089500 | Neuse River at Kinston, NC |
| 10 | 05420500 | Mississippi River at Clinton, IA |
| 11 | 06934500 | Missouri River at Hermann, MO |
| 12 | 07022000 | Mississippi River at Thebes, IL |
| 13 | 05330000 | Minnesota River near Jordan, MN |
| 14 | 03303280 | Ohio River at Cannelton Dam, IN |
| 15 | 08116650 | Brazos River near Rosharon, TX |
| 16 | 11447650 | Sacramento River at Freeport, CA |
| 17 | 14211720 | Willamette River at Portland, OR |
| 18 | 09380000 | Colorado River at Lees Ferry, AZ |

### A.2 Selection rule
- For every candidate, download parameter codes 00631 (nitrate + nitrite) and 00665 (total phosphorus) from the legacy WQP endpoint, with the same URL as round 1.
- Clean with `../data/clean_wq_panel.py`, **unchanged**. It keeps records with ≥ 300 samples over ≥ 15 years.
- **Every** kept record is used; none is chosen by hand.
- Part A runs only if the kept records cover **≥ 10 distinct sites**. Otherwise Part A is reported as not run, with the counts, and no site is added after seeing data.
- Failed downloads are retried up to 3 times. A record that still fails is recorded as unavailable.

### A.3 Methods, splits, scoring
Exactly as round 1 (`../02_validation_plan.md` §2, A.1): REF (§8 reference, non-detects at ln DL − ln 2); D (`decompose` defaults, now with the limit rule); L (K = 4, descriptive); 20 splits per record with `default_rng(split).permutation`; RMSE on ln(concentration) of held-out detected values inside the training span.

**Synthetic designs (descriptive):** D01–D20 with **new seeds**, replicate `r` of design `k` using `default_rng(1_990_000 + 1_000 k + r)`, 100 replicates each. Same metric as round 1; flag `R_design > 1.10`.

### A.4 Pass rule (unchanged from round 1)
Geometric mean of `R_rec` (D) ≤ 1.02 **and** max `R_rec` ≤ 1.05 over the kept new records.

The report states, for each record, the censored share and `diagnostics['n_censored_zero_weight']` (from a fit to the whole record). That lets any shortfall be attributed either to non-detects or to the systematic smoother-window gap seen in round 1 (about 2 %).

## Part B: the cells that failed in round 1, plus new neighbours

### B.1 Data-generating process
As in round 1 (`../run_part_b.py`, base scenario: 20 years, monthly, σ = 0.5, fixed seasonality), with only the stated factor changed. Run `r` of cell `Cc` uses `np.random.SeedSequence([200 + c, r])` (new seeds), and `random_state = 2_000_000 · c + r` for `decompose`.

| Cell | Change from base | β (ln/yr) | Runs |
|---|---|---|---|
| C1 | 50 % left-censored (DL at the 50 % quantile) | 0 | 500 |
| C2 | 50 % left-censored | 0.025 | 500 |
| C3 | 40 % left-censored (DL at the 40 % quantile) | 0 | 500 |
| C4 | 40 % left-censored | 0.025 | 500 |
| C5 | AR(1): Ornstein–Uhlenbeck, correlation 0.6 at a lag of 1/12 yr | 0 | 500 |
| C6 | AR(1): correlation 0.45 at a lag of 1/12 yr | 0 | 500 |

### B.2 Methods per run
- **SK:** `seasonal_trend_test` with MannKS defaults (`season_type='month'`).
- **D-global:** `decompose` defaults, then `deseasonalized_trend_test`.
  - C1–C4: with no autocorrelation option. Record whether the censoring guard fired.
  - C5–C6: with `autocorr_method='block_bootstrap'` (`n_bootstrap=1000`, `block_size='auto'`, `random_state=run`). Uncorrected and `yue_wang` results are recorded descriptively. Record whether the autocorrelation guard fired.
- **SK with `block_bootstrap`:** runs 0–99 of C5–C6, descriptive.

### B.3 Pass criteria (decided with the author before this commit)
- **C1–C4, censoring.** Round 1's decision was "document and guard, do not fix", so these cells are judged on the guard and on whether the test errs on the safe side.
  - The censoring guard fires in **≥ 99 %** of runs in each cell.
  - D-global 95 % slope-interval coverage is **≥ 0.90** in each cell.
  - Rejection rate (C1, C3) and power against SK (C2, C4) are **descriptive**.
- **C5–C6, autocorrelation.**
  - D-global coverage with `block_bootstrap` is **≥ 0.90** in each cell (round 1's coverage rule, now with block bootstrap).
  - Rejection rates are reported, and any above 0.10 is flagged, as in round 1. There is no pass rule on them.
- **Exceptions:** ≤ 1 % of runs in each cell.

## Outputs and stop rule
- `results/part_a_real.jsonl`, `results/part_a_synthetic.jsonl`, `results/part_b.jsonl`; `02_report.md` and `figures/`, from `report2.py`.
- A timing pilot (2 runs per Part B cell, 1 split per record) may run before the harness commit. Only run times and exceptions are read; the outputs are deleted.
- Stop on any failed criterion. Do not tune.

## Added before the harness commit (no analysis run yet)

- **Download** (`fetch_wqp.py`, log in `data/wq_panel_raw/download_log.tsv`): all 36 records downloaded on the first attempt. Hashes are in `data/wq_panel_raw/SHA256SUMS`.
- **Cleaning** (unchanged script, log in `data/cleaning_log.txt`): **29 records from 15 sites kept** (≥ 10 required). Dropped by the 300-sample / 15-year rule:
  - 01357500, both parameters;
  - 01576000, both parameters;
  - 05330000, both parameters;
  - 08116650 nitrate.

  The only detection-condition text is "Not Detected", and the only units are mg/l as N and mg/l as P.
- **Timing pilot** (2 runs per cell, 1 split per record, 1 synthetic replicate; outputs deleted, only run times and exceptions read): no exceptions.
  - Part B: about 2–3 s per run in C1–C4; about 24 s per run in C5–C6 while the SK block bootstrap is included (runs 0–99).
  - Part A: about 2 s per real split.
  - Expected total: about 4–5 CPU-hours.
