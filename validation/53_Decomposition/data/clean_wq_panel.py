"""Cleaning script for validation/data/wq_panel/ (the 17-record USGS panel), exactly as run on
2026-11-28 for the third pre-registered decomposition validation.

Raw inputs: validation/data/wq_panel_raw/<site>_<pcode>.csv (Water Quality Portal legacy endpoint
https://www.waterqualitydata.us/data/Result/search?siteid=USGS-<site>&pCode=<pcode>&mimeType=csv&zip=no,
downloaded 2026-11-28; SHA-256 hashes in wq_panel_raw/SHA256SUMS).

Known limitations of this cleaning (kept as run, so the published v3 results are reproducible):
  * ActivityTypeCode filter removes types containing "Quality Control|Blank|Spike|Replicate";
    "Not determined" rows are KEPT.
  * Units: any unit starting with "mg/l" is kept (unit taken from the detection-limit column for
    non-detects).
  * Same-timestamp duplicates are averaged by arithmetic mean of value/limit and flagged censored
    only if ALL duplicates are censored. That rule would mix a limit with detected values in a partly
    censored group, but the snapshot has NO such groups (checked: 0 mixed groups), so no value
    substitution occurred.
  * Missing sample time -> 12:00.

Run from the repository root (reads raw files as data only):
    python -I validation/data/clean_wq_panel.py validation/data/wq_panel_raw validation/data/wq_panel
"""
import glob
import os
import sys

import numpy as np
import pandas as pd


def main(src: str, dst: str) -> None:
    os.makedirs(dst, exist_ok=True)
    for f in sorted(glob.glob(os.path.join(src, "*.csv"))):
        site, p = os.path.basename(f)[:-4].split("_")
        df = pd.read_csv(f, low_memory=False)
        d = df[~df["ActivityTypeCode"].astype(str).str.contains("Quality Control|Blank|Spike|Replicate", na=False)].copy()
        if "ActivityMediaName" in d:
            d = d[d["ActivityMediaName"].astype(str).str.lower().eq("water")]
        d["censored"] = d["ResultDetectionConditionText"].notna()
        dl = pd.to_numeric(d["DetectionQuantitationLimitMeasure/MeasureValue"], errors="coerce")
        d["value"] = np.where(d["censored"], dl, pd.to_numeric(d["ResultMeasureValue"], errors="coerce"))
        unit = d["ResultMeasure/MeasureUnitCode"].where(
            d["ResultMeasure/MeasureUnitCode"].notna(), d["DetectionQuantitationLimitMeasure/MeasureUnitCode"]
        ).astype(str).str.lower()
        d = d[np.isfinite(d["value"]) & (d["value"] > 0) & unit.str.startswith("mg/l")]
        d["datetime"] = pd.to_datetime(
            d["ActivityStartDate"].astype(str) + " " + d["ActivityStartTime/Time"].fillna("12:00:00").astype(str),
            errors="coerce",
        )
        d = d[d["datetime"].notna()]
        d["event"] = d["HydrologicEvent"].fillna("Unknown")
        g = (d.sort_values("datetime").groupby("datetime")
             .agg(value=("value", "mean"), censored=("censored", "all"), event=("event", "first")).reset_index())
        span = (g.datetime.max() - g.datetime.min()).days / 365.25
        keep = len(g) >= 300 and span >= 15
        print(site, p, len(g), round(span, 1), "censored", int(g.censored.sum()), "keep", keep)
        if keep:
            g["date"] = g["datetime"].dt.strftime("%Y-%m-%d %H:%M")
            g[["date", "value", "censored", "event"]].to_csv(os.path.join(dst, f"{site}_{p}.csv"), index=False)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
