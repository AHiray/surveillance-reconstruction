#!/usr/bin/env python3
"""Audit and summarize the completed, exploratory three-dataset proposal run.

No inference or tuning occurs here. Forecast error uses one copy per threshold-
invariant prediction; surveillance uses the issuance-defined calendar rule.
Origins are averaged within site/phase, phases within site, then sites equally.
"""
from __future__ import annotations

import argparse
from datetime import date
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_results import (boolean_values, classification_metrics, site_macro,
                             stable_seed, synchronized_bootstrap)

ROOT = Path(__file__).resolve().parents[1]
GROUP = ["dataset", "scenario", "lag", "horizon"]
KEY = GROUP + ["stream_id", "seed", "origin"]
CONTRASTS = [("fgr", "equal4"), ("fgr", "kalman_level"),
             ("fgr", "fixed4"), ("fgr", "missing"),
             ("fgr_direction", "fgr"), ("flow_linear", "linear"),
             ("equal_flow5", "equal4"), ("fgr_flow5", "equal_flow5"),
             ("fgr_flow5", "fgr")]


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def clean_json(value):
    if isinstance(value, dict):
        return {str(k): clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def load_and_check(source):
    columns = KEY + ["role", "split", "method", "threshold", "mae", "n_targets",
        "n_feedback", "n_unique_feedback", "trend_valid", "actual_rise",
        "predicted_rise", "predicted_rise_calendar", "reconstruction_mae",
        "n_reconstruction_targets"]
    pieces, input_rows = [], 0
    for chunk in pd.read_csv(source, usecols=columns, chunksize=100000):
        input_rows += len(chunk)
        pieces.append(chunk.loc[chunk.split.eq("test")])
    data = pd.concat(pieces, ignore_index=True)
    del pieces
    if data.empty:
        raise ValueError("No test outcomes; validation is not a substitute")
    for column in ["dataset", "scenario", "stream_id", "role", "split", "method"]:
        data[column] = data[column].astype("category")
    row_key = KEY + ["threshold", "method"]
    assert not data.duplicated(row_key).any(), "Duplicate method/origin/threshold"
    assert np.isfinite(data.mae).all() and data.mae.ge(0).all()
    for column in ["trend_valid", "actual_rise", "predicted_rise", "predicted_rise_calendar"]:
        data[column] = boolean_values(data[column])
    assert data.trend_valid.notna().all()
    valid = data.trend_valid.eq(1)
    assert data.loc[valid, ["actual_rise", "predicted_rise_calendar"]].isin([0, 1]).all().all()
    assert data.loc[~valid, "actual_rise"].isna().all()
    for column in ["actual_rise", "trend_valid", "n_targets", "n_feedback", "n_unique_feedback", "role"]:
        assert data.groupby(KEY + ["threshold"], observed=True)[column].nunique(dropna=False).eq(1).all(), column
    for dataset, group in data.groupby("dataset", observed=True):
        methods = set(group.method)
        assert group.groupby(KEY + ["threshold"], observed=True).method.nunique().eq(len(methods)).all(), dataset
    for column in ["mae", "reconstruction_mae", "n_reconstruction_targets"]:
        assert data.groupby(KEY + ["method"], observed=True)[column].nunique(dropna=False).eq(1).all(), column
    thresholds = sorted(data.threshold.unique().tolist())
    assert data.groupby(KEY + ["method"], observed=True).threshold.nunique().eq(len(thresholds)).all()
    audit = dict(input_rows=input_rows, test_rows=len(data),
        methods_by_dataset={d: sorted(g.method.unique().tolist()) for d, g in data.groupby("dataset", observed=True)},
        test_sites_by_dataset=data.groupby("dataset", observed=True).stream_id.nunique().to_dict(),
        thresholds=thresholds, paired_origin_threshold_groups=data.groupby(KEY + ["threshold"], observed=True).ngroups,
        matching_checks="All method rows have identical outcomes, target counts, feedback counts and site roles",
        legacy_vs_calendar_labeled_decisions_changed=int((valid & data.predicted_rise.ne(data.predicted_rise_calendar)).sum()))
    return data, audit


def cohorts(data):
    yield "all", data
    for role, group in data.groupby("role", sort=True, observed=True):
        yield role, group
    supported, _ = sufficient_support(data)
    if len(supported):
        yield "at_least_10_origins_each_phase_condition_specific", supported


def sufficient_support(data):
    """A retrospective sensitivity cohort, not a prospective eligibility rule."""
    reference = data[data.method.eq("fgr") & data.threshold.eq(data.threshold.min())]
    eligible, rows = [], []
    for values, group in reference.groupby(GROUP, sort=True, observed=True):
        phases = set(group.seed)
        counts = group.groupby(["stream_id", "seed"], observed=True).origin.nunique()
        sites = []
        for site, by_phase in counts.groupby(level="stream_id", observed=True):
            if set(by_phase.index.get_level_values("seed")) == phases and by_phase.ge(10).all():
                sites.append(site)
                eligible.append((*values, site))
        rows.append(dict(zip(GROUP, values), evaluated_sites=group.stream_id.nunique(),
            supported_sites=len(sites), phases=sorted(phases), sites=sorted(sites)))
    index = pd.MultiIndex.from_frame(data[GROUP + ["stream_id"]])
    return data.loc[index.isin(eligible)], rows


def summarize(data):
    maes, surveillance, site_rows, reconstruction = [], [], [], []
    forecast = data[data.threshold.eq(data.threshold.min())]
    assert not forecast.duplicated(KEY + ["method"]).any()
    for cohort, subset in cohorts(forecast):
        for values, group in subset.groupby(GROUP + ["method"], sort=True, observed=True):
            row = dict(zip(GROUP + ["method"], values), cohort=cohort)
            reduced = site_macro(group, ["mae", "n_feedback", "n_unique_feedback"])
            support = group.groupby("stream_id", observed=True).origin.nunique()
            maes.append(dict(row, site_macro_mae=reduced.mae.mean(), n_sites=len(reduced),
                origin_phase_rows=len(group), unique_site_origins=int(support.sum()),
                min_origins_per_site=int(support.min()), median_origins_per_site=support.median(),
                max_origins_per_site=int(support.max()), sites_under_10_origins=int(support.lt(10).sum()),
                mean_feedback_origins=reduced.n_feedback.mean(),
                mean_unique_feedback_observations=reduced.n_unique_feedback.mean()))
            for site, values in reduced.iterrows():
                site_rows.append(dict(row, stream_id=site, **values.to_dict(),
                    unique_origins=int(support[site])))
            available = group[group.reconstruction_mae.notna()]
            if len(available):
                rec = site_macro(available, ["reconstruction_mae", "mae", "n_reconstruction_targets"])
                correlations = []
                for (site, seed), observations in available.groupby(["stream_id", "seed"], observed=True):
                    if len(observations) >= 3 and observations.reconstruction_mae.nunique() > 1 and observations.mae.nunique() > 1:
                        correlations.append(dict(stream_id=site, seed=seed,
                            correlation=observations.reconstruction_mae.rank().corr(observations.mae.rank())))
                corr = (pd.DataFrame(correlations).groupby("stream_id").correlation.mean()
                        if correlations else pd.Series(dtype=float))
                reconstruction.append(dict(row, n_sites=len(rec), origin_phase_rows=len(available),
                    site_macro_reconstruction_mae=rec.reconstruction_mae.mean(),
                    site_macro_forecast_mae_on_same_rows=rec.mae.mean(),
                    site_macro_reconstruction_target_count=rec.n_reconstruction_targets.mean(),
                    site_macro_within_run_rank_correlation=corr.mean(), n_sites_defined_correlation=len(corr)))
    calendar = data.drop(columns="predicted_rise").rename(columns={"predicted_rise_calendar": "predicted_rise"})
    for cohort, subset in cohorts(calendar):
        for values, group in subset.groupby(GROUP + ["threshold", "method"], sort=True, observed=True):
            metrics = classification_metrics(group)
            metrics["site_macro_sensitivity"] = metrics["site_macro_recall"]
            metrics["site_macro_false_positive_rate"] = 1 - metrics["site_macro_specificity"]
            metrics["n_sites_defined_sensitivity"] = metrics["n_sites_defined_recall"]
            metrics["n_sites_defined_false_positive_rate"] = metrics["n_sites_defined_specificity"]
            surveillance.append(dict(zip(GROUP + ["threshold", "method"], values),
                cohort=cohort, n_sites=group.stream_id.nunique(), origin_phase_rows=len(group), **metrics))
    return [pd.DataFrame(x) for x in [maes, surveillance, site_rows, reconstruction]]


def paired_effects(data):
    forecast = data[data.threshold.eq(data.threshold.min())]
    rows = []
    rng = np.random.default_rng(8803)
    for cohort, subset in cohorts(forecast):
        for values, group in subset.groupby(GROUP, sort=True, observed=True):
            for method, reference in CONTRASTS:
                if not {method, reference}.issubset(set(group.method)):
                    continue
                a = group[group.method.eq(method)][KEY + ["mae"]]
                b = group[group.method.eq(reference)][KEY + ["mae"]]
                paired = a.merge(b, on=KEY, suffixes=("_method", "_reference"), validate="one_to_one")
                assert len(paired) == len(a) == len(b), "Unmatched paired comparison"
                per_site = site_macro(paired, ["mae_method", "mae_reference"])
                differences = (per_site.mae_method - per_site.mae_reference).to_numpy()
                lo = hi = np.nan
                if len(differences) > 1:
                    draws = differences[rng.integers(0, len(differences), size=(2000, len(differences)))].mean(axis=1)
                    lo, hi = np.quantile(draws, [.025, .975])
                block_result = {}
                if cohort == "all" and values[2] == 0 and values[3] == 14:
                    block_input = paired.copy()
                    block_input["difference"] = block_input.mae_method - block_input.mae_reference
                    block_input["origin"] = pd.to_datetime(block_input.origin.map(date.fromordinal))
                    block_rng = np.random.default_rng(stable_seed(8803, (*values, method, reference, 4)))
                    block_result = {f"calendar_block_{k}": v for k, v in
                        synchronized_bootstrap(block_input, 4, 2000, block_rng).items()}
                reference_mae = per_site.mae_reference.mean()
                rows.append(dict(zip(GROUP, values), cohort=cohort, method=method, reference=reference,
                    n_sites=len(per_site), paired_origin_phase_rows=len(paired),
                    method_mae=per_site.mae_method.mean(), reference_mae=reference_mae,
                    mean_paired_difference=differences.mean(),
                    relative_change_percent=100 * differences.mean() / reference_mae if reference_mae else np.nan,
                    descriptive_site_bootstrap_low=lo, descriptive_site_bootstrap_high=hi,
                    sites_method_better=int((differences < 0).sum()),
                    sites_equal=int((differences == 0).sum()), **block_result))
    return pd.DataFrame(rows)


def flow_support(folder, test_start):
    """Inspect cached origins and available paired flow; no model inference."""
    source = ROOT / "data/processed/swiss_observations.csv"
    source_hash = digest(source)
    data = pd.read_csv(source, usecols=["stream_id", "date", "flow"])
    data["day"] = data.date.map(lambda x: date.fromisoformat(x).toordinal())
    groups = {site: group.sort_values("day") for site, group in data.groupby("stream_id")}
    rows = []
    for path in sorted((folder / "cache").glob("*.json")):
        meta = json.loads(path.read_text())
        assert meta["data"] == source_hash, "Flow diagnostic input differs from cached data"
        group = groups[meta["stream_id"]]
        days, flows = group.day.to_numpy(), group.flow.to_numpy(float)
        with np.load(path.with_suffix(".npz")) as cache:
            origins, mask, predictions = cache["origins"], cache["mask"], cache["forecasts"]
            assert len(mask) == len(days)
            counts = dict(test_cached_origins=0, invalid_flow_fallback_origins=0,
                          constant_positive_flow_origins=0, valid_variable_flow_origins=0,
                          fallback_or_constant_forecasts_equal=0)
            max_identity_difference = 0.0
            for i in np.flatnonzero(origins >= test_start):
                origin = origins[i]
                available = mask & (days + meta["lag"] <= origin) & (days >= origin - 255)
                q = flows[available]
                assert len(q) >= 3, "Cached origin violates minimum retained context support"
                counts["test_cached_origins"] += 1
                invalid = not np.all(np.isfinite(q) & (q > 0))
                constant = not invalid and np.all(q == q[0])
                if invalid:
                    counts["invalid_flow_fallback_origins"] += 1
                elif constant:
                    counts["constant_positive_flow_origins"] += 1
                else:
                    counts["valid_variable_flow_origins"] += 1
                if invalid or constant:
                    # Identical contexts may differ slightly across float32 batches.
                    difference = float(np.max(np.abs(predictions[i, 1] - predictions[i, 5])))
                    max_identity_difference = max(max_identity_difference, difference)
                    assert np.allclose(predictions[i, 1], predictions[i, 5], rtol=1e-5, atol=1e-5)
                    counts["fallback_or_constant_forecasts_equal"] += 1
        n = counts["test_cached_origins"]
        rows.append(dict(**{k: meta[k] for k in ["dataset", "stream_id", "scenario", "seed", "lag"]},
            **counts, invalid_flow_fallback_fraction=counts["invalid_flow_fallback_origins"] / n if n else np.nan,
            constant_positive_flow_fraction=counts["constant_positive_flow_origins"] / n if n else np.nan,
            max_fallback_or_constant_forecast_abs_difference=max_identity_difference))
    table = pd.DataFrame(rows)
    totals = table[list(counts)].sum().astype(int).to_dict()
    n = totals["test_cached_origins"]
    summary = dict(**totals, invalid_flow_fallback_fraction=totals["invalid_flow_fallback_origins"] / n if n else None,
        constant_positive_flow_fraction=totals["constant_positive_flow_origins"] / n if n else None,
        max_fallback_or_constant_forecast_abs_difference=table.max_fallback_or_constant_forecast_abs_difference.max(),
        identity_comparison_atol=1e-5, identity_comparison_rtol=1e-5,
        source_sha256=source_hash,
        note="Counts are cached test origin/phase/lag records, not independent observations. Invalid retained flow forces ordinary linear reconstruction; constant positive flow is also identical to linear. Valid variable flow permits the extension but does not prove forecast benefit.")
    return table, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "results/proposal_run/evaluation.csv.gz")
    args = parser.parse_args()
    output = args.input.parent / "analysis"
    output.mkdir(parents=True, exist_ok=True)
    runner_manifest = json.loads((args.input.parent / "manifest.json").read_text())
    assert not runner_manifest["smoke"], "This analysis requires the completed full run"
    expected = {(d, s, seed, lag) for d in ["cdc", "stanford", "swiss"]
        for s in ["native", "weekly", "outage"] for seed in ([0] if s == "native" else [0, 1, 2])
        for lag in [0, 2, 7]}
    actual = {(r["dataset"], r["scenario"], r["seed"], r["lag"])
              for r in runner_manifest["coverage"] if r["runs"] > 0}
    assert actual == expected, f"Incomplete run matrix: missing {expected-actual}, extra {actual-expected}"
    source_hash = digest(args.input)
    data, audit = load_and_check(args.input)
    _, audit["condition_specific_support"] = sufficient_support(data)
    audit["complete_dataset_scenario_phase_lag_cells"] = len(actual)
    mae, surveillance, sites, reconstruction = summarize(data)
    effects = paired_effects(data)
    tables = dict(mae_summary=mae, surveillance_summary=surveillance, site_mae=sites,
                  reconstruction_diagnostics=reconstruction, paired_mae_effects=effects)
    for name, frame in tables.items():
        frame.to_csv(output / f"{name}.csv", index=False)
    timing = []
    for path in sorted((args.input.parent / "cache").glob("*.json")):
        meta = json.loads(path.read_text())
        timing.append({k: meta[k] for k in ["dataset", "stream_id", "scenario", "seed", "lag", "contexts", "inference_seconds", "preparation_seconds"]})
    timing = pd.DataFrame(timing)
    timing.to_csv(output / "inference_timing.csv", index=False)
    flow_table, flow_report = flow_support(args.input.parent,
        date.fromisoformat(runner_manifest["config"]["swiss_test_start"]).toordinal())
    flow_table.to_csv(output / "flow_support.csv", index=False)
    primary_mae = mae[mae.cohort.eq("all") & mae.horizon.eq(14) & mae.lag.eq(0)
                      & mae.method.isin(["fgr", "equal4", "kalman_level", "linear", "flow_linear", "equal_flow5", "fgr_flow5"])]
    primary_rise = surveillance[surveillance.cohort.eq("all") & surveillance.horizon.eq(14)
        & surveillance.lag.eq(0) & surveillance.threshold.eq(.25)
        & surveillance.method.isin(["fgr", "equal4", "kalman_level", "linear", "flow_linear", "equal_flow5", "fgr_flow5"])]
    primary_effects = effects[effects.cohort.eq("all") & effects.horizon.eq(14) & effects.lag.eq(0)]
    report = dict(audit=audit, primary_endpoint="14 days; zero assumed reporting lag; 25% rise threshold",
        primary_mae=primary_mae.to_dict("records"),
        primary_rise=primary_rise[["dataset", "scenario", "method", "n_sites", "site_macro_sensitivity",
            "site_macro_false_positive_rate", "site_macro_precision", "site_macro_coverage",
            "n_sites_defined_sensitivity", "n_sites_defined_false_positive_rate"]].to_dict("records"),
        primary_paired_effects=primary_effects.to_dict("records"),
        flow_support=flow_report,
        new_swiss_inference=dict(cache_runs=len(timing), contexts=int(timing.contexts.sum()),
            inference_seconds=float(timing.inference_seconds.sum()), preparation_seconds=float(timing.preparation_seconds.sum())),
        limitations=["All new comparisons are exploratory after earlier CDC/San Jose results and Swiss data inspection.",
            "Surveillance predictions use all seven calendar days of the final forecast week; labels use available uncensored observations.",
            "Label coverage is conditional on evaluated origins with an exact future target, not all prospective origins.",
            "Rise labels are mask-dependent; cross-condition values are not identical epidemic events.",
            "Site-only intervals do not capture temporal uncertainty. Primary all-site comparisons additionally use sites plus synchronized four-week circular calendar blocks, 2,000 draws; common time shocks are retained but these remain exploratory intervals without multiplicity correction.",
            "Single-site San Jose has temporal-block intervals only; it cannot establish between-site generalization. Undefined classification denominators remain missing.",
            "The sufficient-support sensitivity requires at least ten evaluated origins in every present phase for each site/condition. Cohorts vary by dataset, scenario, lag and horizon, and are defined retrospectively.",
            "Repeated phases, overlapping horizons and thresholds are not independent samples. MAE is deduplicated across thresholds.",
            "No event-level detection delay or clinical outcome has been evaluated.",
            "Swiss tests have flow-specific results; the completed matrix includes all three lags and sampling conditions for every dataset."])
    (output / "report.json").write_text(json.dumps(clean_json(report), indent=2, allow_nan=False) + "\n")
    manifest = dict(source=str(args.input.relative_to(ROOT)), source_sha256=source_hash,
        script_sha256=digest(__file__), metric_helper_sha256=digest(ROOT / "scripts/analyze_results.py"),
        selection_sha256=digest(args.input.parent / "selection.json"),
        runner_manifest_sha256=digest(args.input.parent / "manifest.json"),
        bootstrap_repeats=2000, random_seed=8803, primary_calendar_block_weeks=4,
        reduction="origin means within site/phase; phase means within site; equal-weight site mean",
        outputs={p.name: digest(p) for p in output.glob("*.csv")}, audit=audit)
    assert digest(args.input) == source_hash, "Source changed during analysis"
    (output / "manifest.json").write_text(json.dumps(clean_json(manifest), indent=2, allow_nan=False) + "\n")
    columns = ["dataset", "scenario", "method", "reference", "n_sites", "relative_change_percent",
               "descriptive_site_bootstrap_low", "descriptive_site_bootstrap_high"]
    print(primary_effects[columns].to_string(index=False))
    print(json.dumps(clean_json(dict(output=str(output), **audit)), indent=2))


if __name__ == "__main__":
    main()
