#!/usr/bin/env python3
"""Summarize tracked ideation without tuning or crossing an unlocked test boundary.

Screen/revise analyze development audit only. Refit analyzes original test
periods (exploratory); confirmation analyzes the fresh, locked CDC cohort.
Both evaluation stages require method_lock.json before their files are read.
No model, measurement cache, or raw outcome file is loaded by this analyzer.
"""
from __future__ import annotations

import argparse
from datetime import date, datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd

try:
    from analyze_results import boolean_values, site_macro, stable_seed, synchronized_bootstrap
except ModuleNotFoundError:
    from scripts.analyze_results import boolean_values, site_macro, stable_seed, synchronized_bootstrap

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results" / "ideation"
GROUP = ["dataset", "scenario", "lag", "horizon"]
KEY = GROUP + ["stream_id", "seed", "origin"]
REFERENCES = ["fgr4", "kalman", "chronos_missing", "static_diverse", "persistence",
              "shrunk_unique", "equal4"]
SCENARIOS = ["native", "weekly", "outage"]
DATASETS = ["cdc", "stanford", "swiss"]
LABELS = {
    "cdc": "CDC", "stanford": "San José", "swiss": "Swiss",
    "native": "Original sampling", "weekly": "One sample/week", "outage": "Observation outages",
    "fgr4": "FGR, four histories", "equal4": "Equal weights, four histories", "kalman": "Kalman local level",
    "chronos_missing": "Chronos, missing values", "persistence": "Persistence",
    "static_diverse": "Fixed heterogeneous blend", "equal_diverse": "Equal heterogeneous blend",
    "shrunk_unique": "Support-shrunk adaptation", "bias_diverse": "Residual-corrected blend",
    "utility_diverse": "Utility-selected blend",
}
STAGE_LABELS = {
    "screen": "Round 1 · development audit · exploratory",
    "revise": "Round 2 · development audit · exploratory",
    "refit": "Original test periods · exploratory after method development",
    "confirmation": "Fresh CDC cohort · locked confirmation",
}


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
    return None if isinstance(value, float) and not np.isfinite(value) else value


def write_json(path, value):
    path.write_text(json.dumps(clean_json(value), indent=2, allow_nan=False) + "\n")


def locked_primary(stage, base=BASE):
    if stage not in STAGE_LABELS:
        raise ValueError(f"Unknown analysis stage: {stage}")
    path = Path(base) / "method_lock.json"
    if not path.exists():
        if stage in {"refit", "confirmation"}:
            raise RuntimeError("A written method lock is required before reading evaluation-stage files")
        return None, None
    lock = json.loads(path.read_text())
    primary = lock.get("primary_method")
    if not isinstance(primary, str) or not primary:
        raise ValueError("Method lock must name primary_method")
    return primary, digest(path)


def load_stage(stage, base=BASE):
    """Read scored rows only after the stage guard; never load raw observations."""
    base = Path(base)
    primary, lock_hash = locked_primary(stage, base)
    folder = base / stage
    source = folder / "selected_origins.csv.gz"
    manifest_path = folder / "manifest.json"
    selection_path = folder / "selection.json"
    manifest = json.loads(manifest_path.read_text())
    expected = manifest.get("files", {}).get(source.name)
    if expected is not None and digest(source) != expected:
        raise ValueError("Scored-origin file differs from its completed-stage manifest")
    expected = manifest.get("files", {}).get(selection_path.name)
    if expected is not None and digest(selection_path) != expected:
        raise ValueError("Frozen selection differs from its completed-stage manifest")
    if stage in {"refit", "confirmation"} and manifest.get("method_lock_sha256") != lock_hash:
        raise ValueError("Evaluation manifest does not bind the current method lock")
    selection = json.loads(selection_path.read_text())
    pieces, input_rows = [], 0
    for chunk in pd.read_csv(source, chunksize=100000):
        input_rows += len(chunk)
        if stage in {"screen", "revise"}:
            if chunk.split.eq("test").any():
                raise ValueError("Development-stage scored file unexpectedly contains test outcomes")
            keep = chunk.split.eq("audit") & chunk.cohort.eq("development") & chunk.role.ne("transfer")
        elif stage == "refit":
            keep = chunk.split.eq("test")
        else:
            keep = chunk.split.eq("test") & chunk.cohort.eq("confirmation") & chunk.role.eq("confirmation")
        pieces.append(chunk.loc[keep].copy())
    frame = pd.concat(pieces, ignore_index=True)
    if frame.empty:
        raise ValueError(f"No eligible scored rows for {stage}")
    if "horizon" not in frame:
        frame["horizon"] = 14  # All ideation rounds are the predeclared 14-day experiment.
    frame["trend_valid"] = boolean_values(frame.trend_valid).eq(1)
    if frame.duplicated(KEY + ["method"]).any():
        raise ValueError("Duplicate method/origin rows")
    if not np.isfinite(frame.mae).all() or frame.mae.lt(0).any():
        raise ValueError("MAE rows must be finite and nonnegative")
    valid = frame.trend_valid
    if not frame.loc[valid, "actual_rise"].isin([0, 1]).all():
        raise ValueError("Evaluable surveillance rows must have binary reference labels")
    if not np.isfinite(frame.loc[valid, "risk_ratio"]).all():
        raise ValueError("Evaluable surveillance rows must have finite forecast ratios")
    for column in ("actual_rise", "trend_valid", "n_targets", "role"):
        if not frame.groupby(KEY, observed=True)[column].nunique(dropna=False).eq(1).all():
            raise ValueError(f"Methods have unmatched reference outcomes/support: {column}")
    for _, group in frame.groupby(GROUP, observed=True):
        if not group.groupby(KEY, observed=True).method.nunique().eq(group.method.nunique()).all():
            raise ValueError("Methods must have identical paired forecast origins")
    audit = dict(stage=stage, label=STAGE_LABELS[stage], primary_method=primary,
                 input_rows=input_rows, analyzed_rows=len(frame),
                 datasets=sorted(frame.dataset.unique()), methods=sorted(frame.method.unique()),
                 analyzed_split="audit" if stage in {"screen", "revise"} else "test",
                 analyzed_roles=sorted(frame.role.unique()),
                 source=str(source.relative_to(ROOT)) if source.is_relative_to(ROOT) else str(source),
                 source_sha256=digest(source), selection_sha256=digest(selection_path),
                 source_manifest_sha256=digest(manifest_path), method_lock_sha256=lock_hash,
                 source_manifest=manifest)
    return frame, selection, audit


def macro(frame, column):
    return float(site_macro(frame, [column])[column].mean()) if len(frame) else np.nan


def cohort_frames(frame, stage):
    if stage == "refit":
        yield "all_original_sites", frame
        for role, group in frame.groupby("role", observed=True):
            yield str(role), group
    else:
        yield "confirmation" if stage == "confirmation" else "development", frame


def threshold_for(selection, dataset, scenario, method):
    info = selection[f"{dataset}|{scenario}"][method]["calibration"]
    threshold = info["threshold"]
    value = float("inf") if threshold in ("infinity", "inf") else float(threshold)
    if np.isnan(value):
        raise ValueError("Frozen alarm threshold cannot be NaN")
    return value, info


def alarm_summary(frame, threshold):
    valid = frame.loc[frame.trend_valid].copy()
    valid["alarm"] = valid.risk_ratio.gt(threshold).astype(float)
    pos, neg = valid[valid.actual_rise.eq(1)], valid[valid.actual_rise.eq(0)]
    return dict(sensitivity=macro(pos, "alarm"), fpr=macro(neg, "alarm"),
                positive_sites=pos.stream_id.nunique(), negative_sites=neg.stream_id.nunique(),
                distinct_positive_site_origins=len(pos[["stream_id", "origin"]].drop_duplicates()),
                distinct_negative_site_origins=len(neg[["stream_id", "origin"]].drop_duplicates()),
                labeled_origin_phase_rows=len(valid))


def summarize(frame, selection, stage):
    mae_rows, alarm_rows = [], []
    for cohort, subset in cohort_frames(frame, stage):
        for values, group in subset.groupby(GROUP + ["method"], observed=True, sort=True):
            meta = dict(zip(GROUP + ["method"], values), stage=stage, cohort=cohort)
            support = dict(n_sites=group.stream_id.nunique(), origin_phase_rows=len(group),
                           unique_site_origins=len(group[["stream_id", "origin"]].drop_duplicates()),
                           n_site_phase_groups=len(group[["stream_id", "seed"]].drop_duplicates()))
            mae_rows.append(dict(meta, **support, site_macro_mae=macro(group, "mae"),
                                 site_macro_signed_error=macro(group, "signed_error")))
            threshold, info = threshold_for(selection, meta["dataset"], meta["scenario"], meta["method"])
            for kind, value in (("raw_1.25", 1.25), ("calibrated", threshold)):
                alarm_rows.append(dict(meta, **support, rule=kind,
                    threshold="infinity" if np.isinf(value) else value,
                    calibration_available=bool(info["available"]),
                    target_fit_fpr_budget=.10 if kind == "calibrated" else np.nan,
                    site_macro_label_coverage=macro(group, "trend_valid"),
                    pooled_label_coverage=float(group.trend_valid.mean()),
                    **alarm_summary(group, value)))
    return pd.DataFrame(mae_rows), pd.DataFrame(alarm_rows)


def paired_effects(frame, primary, stage, draws=2000):
    """Paired MAE contrasts; same resampled calendar weeks across sites/phases."""
    if primary is None or primary not in set(frame.method):
        return pd.DataFrame(), pd.DataFrame()
    rows, site_rows = [], []
    for values, group in frame.groupby(GROUP, observed=True, sort=True):
        candidate = group[group.method.eq(primary)]
        for reference in REFERENCES:
            if reference == primary or reference not in set(group.method):
                continue
            control = group[group.method.eq(reference)]
            paired = candidate[KEY + ["role", "mae"]].merge(
                control[KEY + ["mae"]], on=KEY, suffixes=("_method", "_reference"), validate="one_to_one")
            if len(paired) != len(candidate) or len(paired) != len(control):
                raise ValueError("Paired contrasts require identical method support")
            paired["difference"] = paired.mae_method - paired.mae_reference
            sites = site_macro(paired, ["mae_method", "mae_reference", "difference"])
            method_mae, reference_mae, difference = sites.mean().to_numpy()
            meta = dict(zip(GROUP, values), stage=stage, method=primary, reference=reference)
            block = paired.copy()
            block["origin"] = pd.to_datetime(block.origin.map(date.fromordinal))
            rng = np.random.default_rng(stable_seed(8803, (stage, *values, primary, reference, 4)))
            interval = synchronized_bootstrap(block, 4, draws, rng)
            rows.append(dict(meta, method_mae=method_mae, reference_mae=reference_mae,
                paired_difference=difference,
                relative_change_percent=100*difference/reference_mae if reference_mae > 0 else np.nan,
                n_sites=len(sites), paired_origin_phase_rows=len(paired),
                unique_site_origins=len(paired[["stream_id", "origin"]].drop_duplicates()),
                n_sites_method_better=int(sites.difference.lt(0).sum()),
                n_sites_equal=int(sites.difference.eq(0).sum()),
                bootstrap_draws=draws, requested_block_weeks=4, ci_level=.95,
                interval_interpretation="Descriptive; no multiplicity correction", **interval))
            for site, row in sites.iterrows():
                support = paired[paired.stream_id.eq(site)]
                site_rows.append(dict(meta, stream_id=site, role=support.role.iloc[0], **row.to_dict(),
                    relative_change_percent=100*row.difference/row.mae_reference if row.mae_reference > 0 else np.nan,
                    origin_phase_rows=len(support), unique_origins=support.origin.nunique(),
                    phases=support.seed.nunique()))
    return pd.DataFrame(rows), pd.DataFrame(site_rows)


def conditional_block_bootstrap(paired, truth_value, draws, rng):
    """Shared-calendar/site resampling for a conditional paired alarm rate.

    This follows analyze_results.synchronized_bootstrap, retaining the FULL
    evaluated calendar span even if a class appears only near one endpoint.
    Units are site/phases with observed support for the specified class, as in
    the reported conditional macro rate. A draw missing support for one of a
    sampled site's observed class-bearing phases is invalid, never silently
    averaged over a smaller set of phases. Thresholds are already fixed.
    """
    calendar = pd.to_datetime(paired.origin.map(date.fromordinal)).dt.to_period("W-SUN").dt.start_time
    first = calendar.min()
    n_weeks = int((calendar.max()-first).days // 7) + 1
    block = min(4, n_weeks)
    work = paired.loc[paired.trend_valid & paired.actual_rise.eq(truth_value)].copy()
    empty = dict(ci_low=np.nan, ci_high=np.nan, bootstrap_valid_draws=0,
                 n_calendar_weeks=n_weeks, effective_block_weeks=block)
    if work.empty:
        return empty
    work["week_index"] = ((calendar.loc[work.index]-first).dt.days // 7).to_numpy()
    units = work[["stream_id", "seed"]].drop_duplicates().sort_values(["stream_id", "seed"]).reset_index(drop=True)
    units["unit_index"] = np.arange(len(units))
    work = work.merge(units, on=["stream_id", "seed"], validate="many_to_one")
    sums = np.zeros((len(units), n_weeks))
    counts = np.zeros_like(sums)
    indices = (work.unit_index.to_numpy(), work.week_index.to_numpy())
    np.add.at(sums, indices, work.difference.to_numpy())
    np.add.at(counts, indices, 1)
    starts = rng.integers(0, n_weeks, size=(draws, int(np.ceil(n_weeks/block))))
    weeks = ((starts[:, :, None]+np.arange(block)) % n_weeks).reshape(draws, -1)[:, :n_weeks]
    flat = weeks + np.arange(draws)[:, None]*n_weeks
    multiplicity = np.bincount(flat.ravel(), minlength=draws*n_weeks).reshape(draws, n_weeks).astype(float)
    numerator, denominator = multiplicity @ sums.T, multiplicity @ counts.T
    values = np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=denominator > 0)
    sites = sorted(units.stream_id.unique())
    site_values = np.empty((draws, len(sites)))
    for i, site in enumerate(sites):
        site_values[:, i] = values[:, units.stream_id.eq(site).to_numpy()].mean(axis=1)
    sampled_sites = rng.integers(0, len(sites), size=(draws, len(sites)))
    scores = site_values[np.arange(draws)[:, None], sampled_sites].mean(axis=1)
    finite = scores[np.isfinite(scores)]
    low, high = np.quantile(finite, [.025, .975]) if len(finite) >= 100 else (np.nan, np.nan)
    return dict(ci_low=low, ci_high=high, bootstrap_valid_draws=len(finite),
                n_calendar_weeks=n_weeks, effective_block_weeks=block)


def paired_alarm_effects(frame, selection, primary, stage, draws=2000):
    """Conditional paired alarm differences at frozen fitting thresholds."""
    if primary is None or primary not in set(frame.method):
        return pd.DataFrame(), pd.DataFrame()
    rows, site_rows = [], []
    for values, group in frame.groupby(GROUP, observed=True, sort=True):
        dataset, scenario = values[:2]
        candidate = group[group.method.eq(primary)]
        primary_threshold, primary_info = threshold_for(selection, dataset, scenario, primary)
        for reference in REFERENCES:
            if reference == primary or reference not in set(group.method):
                continue
            reference_threshold, reference_info = threshold_for(selection, dataset, scenario, reference)
            control = group[group.method.eq(reference)]
            paired = candidate[KEY + ["role", "trend_valid", "actual_rise", "risk_ratio"]].merge(
                control[KEY + ["risk_ratio"]], on=KEY, suffixes=("_method", "_reference"), validate="one_to_one")
            if len(paired) != len(candidate) or len(paired) != len(control):
                raise ValueError("Alarm contrasts require identical method support")
            paired["alarm_method"] = paired.risk_ratio_method.gt(primary_threshold).astype(float)
            paired["alarm_reference"] = paired.risk_ratio_reference.gt(reference_threshold).astype(float)
            paired["difference"] = paired.alarm_method-paired.alarm_reference
            for metric, truth_value in (("sensitivity", 1), ("fpr", 0)):
                conditional = paired[paired.trend_valid & paired.actual_rise.eq(truth_value)]
                sites = site_macro(conditional, ["alarm_method", "alarm_reference", "difference"])
                method_rate, reference_rate, difference = sites.mean().to_numpy()
                meta = dict(zip(GROUP, values), stage=stage, method=primary, reference=reference,
                            rule="calibrated", metric=metric)
                rng = np.random.default_rng(stable_seed(8803, (stage, *values, primary, reference, metric, 4)))
                interval = conditional_block_bootstrap(paired, truth_value, draws, rng)
                rows.append(dict(meta, method_rate=method_rate, reference_rate=reference_rate,
                    paired_difference=difference, difference_percentage_points=100*difference,
                    n_sites_defined=len(sites), class_origin_phase_rows=len(conditional),
                    distinct_class_site_origins=len(conditional[["stream_id", "origin"]].drop_duplicates()),
                    n_class_site_phase_groups=len(conditional[["stream_id", "seed"]].drop_duplicates()),
                    primary_threshold="infinity" if np.isinf(primary_threshold) else primary_threshold,
                    reference_threshold="infinity" if np.isinf(reference_threshold) else reference_threshold,
                    primary_calibration_available=primary_info["available"],
                    reference_calibration_available=reference_info["available"],
                    bootstrap_draws=draws, requested_block_weeks=4, ci_level=.95,
                    interval_interpretation="Descriptive marginal interval; no multiplicity correction; thresholds frozen",
                    **interval))
                for site, row in sites.iterrows():
                    support = conditional[conditional.stream_id.eq(site)]
                    site_rows.append(dict(meta, stream_id=site, role=support.role.iloc[0], **row.to_dict(),
                        class_origin_phase_rows=len(support), distinct_class_origins=support.origin.nunique(),
                        class_phases=support.seed.nunique()))
    return pd.DataFrame(rows), pd.DataFrame(site_rows)


def make_figures(mae, alarms, effects, sites, primary, stage, folder, alarm_effects=None):
    os.environ.setdefault("MPLCONFIGDIR", str(Path(__import__("tempfile").gettempdir()) / "epi-ideation-matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    folder.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": .18, "savefig.dpi": 180})
    primary_cohort = "all_original_sites" if stage == "refit" else "confirmation" if stage == "confirmation" else "development"
    mae = mae[mae.cohort.eq(primary_cohort)]
    alarms = alarms[alarms.cohort.eq(primary_cohort)]
    datasets = [d for d in DATASETS if d in set(mae.dataset)]
    scenarios = [s for s in SCENARIOS if s in set(mae.scenario)]
    order = ["fgr4", "equal4", "kalman", "chronos_missing", "persistence", "static_diverse",
             "equal_diverse", "shrunk_unique", "bias_diverse", "utility_diverse"]
    methods = list(dict.fromkeys(([primary] if primary else []) + order))
    methods = [m for m in methods if m in set(mae.method)]
    colors = {m: plt.get_cmap("tab10")(i % 10) for i, m in enumerate(methods)}
    paths = []

    def save(fig, name):
        extra_artists = list(fig.texts) + list(fig.legends)
        extra_artists += [artist for ax in fig.axes for artist in
                          (ax.title, ax.xaxis.label, ax.yaxis.label)]
        for suffix in ("png", "pdf"):
            path = folder / f"{name}.{suffix}"
            fig.savefig(path, bbox_inches="tight", bbox_extra_artists=extra_artists,
                        pad_inches=.3 if stage == "confirmation" else .1)
            paths.append(path)
        plt.close(fig)

    def axes_grid(height=2.8):
        fig, axes = plt.subplots(len(datasets), len(scenarios), squeeze=False,
                                 figsize=(12.2, height*len(datasets)+(1.8 if stage == "confirmation" else 1.0)))
        for ax in axes.flat:
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        return fig, axes

    fig, axes = axes_grid(3.0)
    for i, dataset in enumerate(datasets):
        for j, scenario in enumerate(scenarios):
            ax = axes[i, j]
            g = mae[mae.dataset.eq(dataset) & mae.scenario.eq(scenario)].set_index("method")
            if "fgr4" not in g.index:
                ax.set_visible(False)
                continue
            reference = float(g.loc["fgr4", "site_macro_mae"])
            for n, method in enumerate(methods):
                if method in g.index and reference > 0:
                    effect = 100*(g.loc[method, "site_macro_mae"]-reference)/reference
                    ax.scatter(effect, n, color=colors[method], s=45 if method == primary else 25,
                               marker="D" if method == primary else "o", zorder=3)
            ax.axvline(0, color=".4", linewidth=.9)
            ax.set_yticks(range(len(methods)), [LABELS.get(m, m) for m in methods] if j == 0 else [])
            ax.invert_yaxis()
            ax.set_title(f"{LABELS[dataset]} | {LABELS[scenario]}", fontsize=10)
            ax.set_xlabel("MAE change vs FGR (%) · lower is better")
    fig.suptitle(STAGE_LABELS[stage], fontsize=13)
    fig.text(.01, .012, "Equal weights for sites after phase averaging. Different datasets retain their own target units. All methods are retained in the tables.", fontsize=8)
    fig.tight_layout(rect=(0, .035, 1, .95))
    save(fig, "relative_mae")

    for rule in ("calibrated", "raw_1.25"):
        fig, axes = axes_grid(2.65)
        x_limits, y_limits = (-2, 102), (-2, 102)
        if stage == "confirmation":
            # One shared zoom for all three conditions; every plotted method
            # determines the bounds. Padding keeps boundary points visible.
            displayed = alarms[alarms.rule.eq(rule) & alarms.method.isin(methods)]
            def zoom_limits(column):
                values = displayed[column].to_numpy(float)
                values = values[np.isfinite(values)]
                maximum = 100*values.max() if len(values) else 0.
                return (-1, max(15., 5*np.ceil(maximum/5)+5))
            x_limits, y_limits = zoom_limits("fpr"), zoom_limits("sensitivity")
        for i, dataset in enumerate(datasets):
            for j, scenario in enumerate(scenarios):
                ax = axes[i, j]
                g = alarms[alarms.dataset.eq(dataset) & alarms.scenario.eq(scenario) & alarms.rule.eq(rule)].set_index("method")
                for method in methods:
                    if method in g.index:
                        row = g.loc[method]
                        if np.isfinite(row.fpr) and np.isfinite(row.sensitivity):
                            ax.scatter(100*row.fpr, 100*row.sensitivity, color=colors[method],
                                       marker="D" if method == primary else "o", s=55 if method == primary else 32,
                                       alpha=.85, zorder=4 if method == primary else 3)
                if rule == "calibrated":
                    ax.axvline(10, color=".35", linestyle="--", linewidth=.8)
                ax.set(xlim=x_limits, ylim=y_limits, xlabel="False-positive rate (%)", ylabel="Sensitivity (%)")
                ax.set_title(f"{LABELS[dataset]} | {LABELS[scenario]}", fontsize=10)
        handles = [Line2D([], [], color=colors[m], marker="D" if m == primary else "o", linestyle="", label=LABELS.get(m, m)) for m in methods]
        legend_title = "Shared zoomed axes; point estimates only" if stage == "confirmation" else None
        fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8,
                   title=legend_title, title_fontsize=8)
        subtitle = "Frozen fitting-period alarm thresholds; dashed line is the 10% fitting budget, not a guarantee" if rule == "calibrated" else "Prediction threshold 1.25; observed rise definition remains 25%"
        fig.suptitle(STAGE_LABELS[stage] + "\n" + subtitle, fontsize=11)
        fig.tight_layout(rect=(0, .11 if len(datasets) > 1 else .21, 1, .91 if len(datasets) > 1 else .84))
        save(fig, f"alarm_tradeoff_{rule}")

    if not effects.empty:
        references = [r for r in REFERENCES if r in set(effects.reference)]
        fig, axes = axes_grid(2.8)
        for i, dataset in enumerate(datasets):
            for j, scenario in enumerate(scenarios):
                ax = axes[i, j]
                g = effects[effects.dataset.eq(dataset) & effects.scenario.eq(scenario)].set_index("reference")
                for n, reference in enumerate(references):
                    s = sites[sites.dataset.eq(dataset) & sites.scenario.eq(scenario) & sites.reference.eq(reference)]
                    offsets = np.linspace(-.13, .13, len(s)) if len(s) > 1 else np.zeros(len(s))
                    ax.scatter(s.difference, n+offsets, color="#6699ad", s=14, alpha=.6, zorder=2)
                    if reference in g.index:
                        row = g.loc[reference]
                        if np.isfinite(row.ci_low) and np.isfinite(row.ci_high):
                            ax.plot([row.ci_low, row.ci_high], [n, n], color="black", linewidth=1.3)
                        ax.scatter(row.paired_difference, n, color="black", marker="D", s=25, zorder=4)
                ax.axvline(0, color=".4", linewidth=.9)
                ax.set_yticks(range(len(references)), ["vs "+LABELS.get(r, r) for r in references] if j == 0 else [])
                ax.invert_yaxis()
                ax.set_title(f"{LABELS[dataset]} | {LABELS[scenario]}", fontsize=10)
                ax.set_xlabel("Paired MAE difference · lower is better")
        fig.suptitle(STAGE_LABELS[stage] + "\nPrimary: " + LABELS.get(primary, primary), fontsize=12)
        fig.text(.01, .012, "Dots: sites. Diamonds: site-macro difference. Lines: descriptive 95% intervals, sites + shared 4-week calendar blocks; no multiplicity correction.", fontsize=8)
        fig.tight_layout(rect=(0, .04, 1, .91))
        save(fig, "paired_site_effects")
    if alarm_effects is not None and not alarm_effects.empty:
        references = [r for r in REFERENCES if r in set(alarm_effects.reference)]
        reference_colors = {r: plt.get_cmap("tab10")(i) for i, r in enumerate(references)}
        fig, axes = axes_grid(2.8)
        for i, dataset in enumerate(datasets):
            for j, scenario in enumerate(scenarios):
                ax = axes[i, j]
                g = alarm_effects[alarm_effects.dataset.eq(dataset) & alarm_effects.scenario.eq(scenario)]
                for reference in references:
                    r = g[g.reference.eq(reference)].set_index("metric")
                    if not {"sensitivity", "fpr"}.issubset(r.index):
                        continue
                    x, y = r.loc["fpr"], r.loc["sensitivity"]
                    if not np.isfinite(x.paired_difference) or not np.isfinite(y.paired_difference):
                        continue
                    color = reference_colors[reference]
                    px, py = 100*x.paired_difference, 100*y.paired_difference
                    if np.isfinite(x.ci_low) and np.isfinite(x.ci_high):
                        ax.plot(100*np.array([x.ci_low, x.ci_high]), [py, py], color=color, alpha=.6, linewidth=1)
                    if np.isfinite(y.ci_low) and np.isfinite(y.ci_high):
                        ax.plot([px, px], 100*np.array([y.ci_low, y.ci_high]), color=color, alpha=.6, linewidth=1)
                    ax.scatter(px, py, color=color, s=30, zorder=3)
                ax.axvline(0, color=".4", linewidth=.8)
                ax.axhline(0, color=".4", linewidth=.8)
                ax.set_title(f"{LABELS[dataset]} | {LABELS[scenario]}", fontsize=10)
                ax.set_xlabel("FPR change (pp)")
                ax.set_ylabel("Sensitivity change (pp)")
                if ax.get_xlim()[1]-ax.get_xlim()[0] < 10:
                    ax.set_xlim(-5, 5)
                if ax.get_ylim()[1]-ax.get_ylim()[0] < 10:
                    ax.set_ylim(-5, 5)
        handles = [Line2D([], [], color=reference_colors[r], marker="o", linestyle="", label="vs "+LABELS.get(r, r)) for r in references]
        fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8)
        fig.suptitle(STAGE_LABELS[stage] + "\n" + LABELS.get(primary, primary) + ": calibrated alarm differences", fontsize=11)
        fig.text(.01, .11 if len(datasets)>1 else .22,
                 "pp = percentage points. Upper left favors the primary. Lines: separate descriptive 95% marginal intervals, not a joint region. Thresholds stay frozen.", fontsize=8)
        fig.tight_layout(rect=(0, .14 if len(datasets)>1 else .27, 1, .91 if len(datasets)>1 else .84))
        save(fig, "paired_alarm_effects")
    return paths


def analyze_stage(stage, base=BASE, draws=2000):
    if draws < 100:
        raise ValueError("At least 100 bootstrap draws are required")
    frame, selection, audit = load_stage(stage, base)
    primary = audit["primary_method"]
    output = Path(base) / "analysis" / stage
    output.mkdir(parents=True, exist_ok=True)
    mae, alarms = summarize(frame, selection, stage)
    effects, sites = paired_effects(frame, primary, stage, draws)
    alarm_effects, alarm_sites = paired_alarm_effects(frame, selection, primary, stage, draws)
    tables = dict(mae_summary=mae, surveillance_summary=alarms,
                  paired_mae_effects=effects, paired_site_effects=sites,
                  paired_alarm_effects=alarm_effects, paired_alarm_site_effects=alarm_sites)
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False)
    figures = make_figures(mae, alarms, effects, sites, primary, stage, output / "figures", alarm_effects)
    status = ("Primary contrasts deferred until a method is locked" if primary is None else
              "Locked primary absent from this round; method summaries only" if primary not in set(frame.method) else "Complete")
    report = dict(stage=stage, label=STAGE_LABELS[stage], primary_method=primary,
        analysis_status=status,
        analyzed_rows=len(frame), datasets=audit["datasets"], methods=audit["methods"],
        mae=mae.to_dict("records"), surveillance=alarms.to_dict("records"), paired_effects=effects.to_dict("records"),
        paired_alarm_effects=alarm_effects.to_dict("records"),
        bootstrap=dict(draws=draws, block_weeks=4, sites_resampled=True, calendar_blocks_shared_across_sites_and_phases=True,
                       minimum_valid_draws_for_interval=100, interpretation="Descriptive; no multiplicity correction",
                       alarm_thresholds="Frozen; never retuned in bootstrap",
                       alarm_calendar="Full evaluated calendar span; conditional class-bearing site/phase units",
                       alarm_interval="Marginal intervals, not a joint sensitivity/FPR confidence region"),
        limitations=[
            "Development audit was used to choose/revise methods; original test periods had been inspected before this ideation loop.",
            "Only the separately locked, previously unselected CDC cohort is labeled fresh confirmation.",
            "MAE and conditional alarm-rate intervals are descriptive; no multiplicity correction or causal significance claim.",
            "A bootstrap replicate is invalid if a sampled site's phase lacks resampled calendar support; valid counts are explicit.",
            "San Jose is one site: resampling its calendar blocks cannot establish between-site generalization.",
            "Fitting-period false-positive budgets do not guarantee achieved audit/test false-positive rates.",
            "The event is always an observed >25% rise; calibration changes prediction thresholds only.",
            "Coverage is conditional on scored origins with an exact future target; phases and overlapping horizons are not independent.",
            "No clinical endpoint or event-level detection delay is measured."],
        figures=[str(path.relative_to(output)) for path in figures])
    write_json(output / "report.json", report)
    manifest = {key: value for key, value in audit.items() if key != "source_manifest"}
    manifest.update(completed_at_utc=datetime.now(timezone.utc).isoformat(),
                    script_sha256=digest(__file__), helper_sha256=digest(ROOT / "scripts/analyze_results.py"),
                    bootstrap_draws=draws,
                    files={str(path.relative_to(output)): digest(path) for path in output.rglob("*")
                           if path.is_file() and path.name != "manifest.json"})
    write_json(output / "manifest.json", manifest)
    print(f"Analyzed {stage}: {len(frame)} rows, {len(effects)} paired contrasts; {output}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stages", nargs="+", choices=list(STAGE_LABELS), default=["screen", "revise"])
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--draws", type=int, default=2000)
    args = parser.parse_args()
    for stage in args.stages:
        analyze_stage(stage, args.base, args.draws)


if __name__ == "__main__":
    main()
