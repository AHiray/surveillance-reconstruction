#!/usr/bin/env python3
"""Prepare observed respv6/SARS-N2 site-dates; no filling or normalization.

Average same-dilution replicate concentrations, including zeros. Exclude entire
dates with multiple dilutions rather than invent an assay-combination rule.
Splits are explicit calendar cutoffs; this is an exploratory benchmark extension.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/swiss/dPCR_time_series_until_2025-05-31.csv"


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def prepare_swiss(raw_path=RAW, *, validation_start, test_start):
    """Return (observations, audit); no writes. Dates are YYYY-MM-DD strings."""
    validation, test = pd.Timestamp(validation_start), pd.Timestamp(test_start)
    if (pd.isna(validation) or pd.isna(test) or validation >= test
            or validation.tz is not None or test.tz is not None
            or validation != validation.normalize() or test != test.normalize()):
        raise ValueError("Require ordered, timezone-naive calendar-date cutoffs")
    raw = pd.read_csv(raw_path, dtype={"ara_id": "string"})
    frame = raw.loc[(raw.assay == "respv6") & (raw.target == "SARS-N2")].copy()
    if frame.empty:
        raise ValueError("No respv6/SARS-N2 observations")
    frame = frame.rename(columns={"wastewater_treatment_plant.name": "site"})
    frame["date"] = pd.to_datetime(frame.collection_date, utc=True).dt.tz_localize(None)
    if not frame.date.eq(frame.date.dt.normalize()).all():
        raise ValueError("Collection timestamps require an explicit daily rule")
    numeric = ["gc_per_lww", "flow", "population", "dilution", "total_droplets"]
    if not np.isfinite(frame[numeric].to_numpy(float)).all():
        raise ValueError("Missing/nonfinite selected measurements or metadata")
    if (frame[["gc_per_lww", "flow"]] < 0).any().any() or (frame[numeric[2:]] <= 0).any().any():
        raise ValueError("Invalid concentration, flow, population, dilution or droplets")
    keys = ["ara_id", "date"]
    if frame[["ara_id", "site", "replicate_id"]].isna().any().any():
        raise ValueError("Missing site or replicate identity")
    if frame.duplicated(keys + ["dilution", "replicate_id"]).any():
        raise ValueError("Duplicate replicate identity; investigate before aggregation")
    if frame.groupby("ara_id").site.nunique().max() != 1 or frame.groupby("site").ara_id.nunique().max() != 1:
        raise ValueError("Plant identifiers and names are not one-to-one")
    groups = frame.groupby(keys)
    if groups[["flow", "population"]].nunique(dropna=False).to_numpy().max() != 1:
        raise ValueError("Inconsistent within-date flow/population metadata")
    excluded = groups.dilution.transform("nunique") > 1
    rejected = frame.loc[excluded, keys].drop_duplicates().copy()
    rejected["date"] = rejected.date.dt.strftime("%Y-%m-%d")
    daily = frame.loc[~excluded].groupby(keys, as_index=False).agg(
        site=("site", "first"), concentration=("gc_per_lww", "mean"),
        n_replicates=("gc_per_lww", "size"), replicate_sd=("gc_per_lww", "std"),
        replicate_min=("gc_per_lww", "min"), replicate_max=("gc_per_lww", "max"),
        dilution=("dilution", "first"), flow=("flow", "first"),
        population=("population", "first"), total_droplets=("total_droplets", "sum"))
    if daily.empty:
        raise ValueError("No single-dilution site-dates remain")
    daily["stream_id"] = "swiss_" + daily.ara_id + "_respv6_sars_n2"
    daily["split"] = np.where(daily.date < validation, "train", np.where(daily.date < test, "validation", "test"))
    daily["date"] = daily.date.dt.strftime("%Y-%m-%d")
    daily["y"] = np.log10(1 + daily.concentration)
    daily["raw_concentration"] = daily.concentration
    daily["censor_lower"] = daily["censor_upper"] = daily.concentration
    daily["is_reported_zero"] = daily.concentration.eq(0).astype(int)
    daily["flow_valid"] = daily.flow.gt(0).astype(int)
    constants = dict(state="CH", country="CH", transform="log10(1+c)",
        is_censored=0, label_exact=1, lod=np.nan, n_samples=1,
        source="Eawag EpiSewer-study pinned snapshot", units="copies/l wastewater",
        sample_matrix="raw wastewater", sample_type="24-hour composite",
        major_lab_method="respv6", pcr_type="digital PCR", gene_targets="SARS-N2")
    daily = daily.assign(**constants).sort_values(["stream_id", "date"]).reset_index(drop=True)
    audit = dict(status="Exploratory extension; no forecast outcomes used in preparation",
        input=dict(path=str(Path(raw_path).resolve()), sha256=digest(raw_path), rows=len(raw)),
        assay="respv6", target="SARS-N2", selected_raw_rows=len(frame),
        excluded_multiple_dilution_rows=int(excluded.sum()),
        excluded_multiple_dilution_site_dates=rejected.to_dict("records"),
        rows=len(daily), sites=int(daily.site.nunique()), first=daily.date.min(), last=daily.date.max(),
        reported_zero_days=int(daily.is_reported_zero.sum()), invalid_flow_days=int((daily.flow_valid == 0).sum()),
        validation_start=validation.date().isoformat(), test_start=test.date().isoformat(),
        split_counts=daily.groupby("split").size().to_dict(),
        split_sites=daily.groupby("split").site.nunique().to_dict(),
        rules={"concentration": "Arithmetic mean of all same-dilution replicate gc_per_lww values, including zeros; already copies/L, no dilution multiplier.",
            "zero": "Reported dPCR zero retained as a point observation, not missingness or an inferred LOD interval. label_exact means reported point, not true absence.",
            "bounds": "censor_lower/upper equal the reported mean for schema compatibility; not biological uncertainty bounds.",
            "flow": "Unmodified source flow units; unit not independently verified. Zero retained with flow_valid=0, not used for normalization.",
            "replicates": "n_replicates counts exported target rows; sample SD (ddof=1). n_samples=1 denotes one daily aggregate, not independent replicate evidence.",
            "dates": "Collection-date finalized snapshot, not report-release vintages. No interpolation or inserted dates.",
            "geography": "state=CH is a country label for schema compatibility, not a Swiss canton.",
            "availability": "Hiding a sample must hide its assay, replicate and flow metadata unless independent flow availability is established."})
    return daily, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation-start", default="2024-07-01")
    parser.add_argument("--test-start", default="2025-01-01")
    args = parser.parse_args()
    daily, audit = prepare_swiss(validation_start=args.validation_start, test_start=args.test_start)
    output = ROOT / "data/processed/swiss_observations.csv"
    manifest = ROOT / "data/manifests/swiss_preparation.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    daily.to_csv(output, index=False)
    audit["output"] = dict(path=str(output.relative_to(ROOT)), sha256=digest(output), bytes=output.stat().st_size)
    audit["script_sha256"] = digest(__file__)
    manifest.write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: audit[key] for key in ("rows", "sites", "split_counts", "reported_zero_days")}))


if __name__ == "__main__":
    main()
