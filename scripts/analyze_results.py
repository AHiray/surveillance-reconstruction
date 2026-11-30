#!/usr/bin/env python3
"""Analyze frozen test forecasts without treating sites/seeds as independent rows.

Primary reduction: mean forecast-origin MAE within each site and mask seed,
then mean seeds within each site, then equal-weight mean sites. Comparisons
join the two methods at identical origins and discard nonfinite pairs jointly.
Uncertainty uses a site bootstrap plus a synchronized circular moving-block
bootstrap on calendar weeks, preserving all mask seeds as repeated conditions.

Example:
    .venv/bin/python scripts/analyze_results.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SOURCE_GROUP = ["dataset", "role", "scenario", "lag", "horizon"]
GROUP = ["dataset", "role", "coverage", "scenario", "lag", "horizon"]
ROW_KEY = SOURCE_GROUP + ["stream_id", "seed", "origin"]
COMPARISONS = (("fgr", "equal4"), ("fgr", "native_missing"),
               ("robust_fgr5", "equal5"), ("robust_fgr5", "fgr5"), ("fgr5", "equal5"))
SCENARIOS = ("native", "weekly", "outage")
LABELS = {
    "native": "Original sampling", "weekly": "One sample/week", "outage": "Observation outages",
    "fgr": "FGR (4 candidates)", "equal4": "Equal weights (4)",
    "native_missing": "Chronos with missing values", "robust_fgr5": "Robust FGR (5 candidates)",
    "fgr5": "FGR (5 candidates)",
    "equal5": "Equal weights (5)", "persistence": "Persistence",
    "kalman_level": "Kalman local level", "kalman_trend": "Kalman local trend",
    "kalman_local_level": "Kalman local level", "kalman_local_trend": "Kalman local trend",
}


def finite_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)


def boolean_values(series: pd.Series) -> pd.Series:
    """Accept CSV booleans and 0/1 while keeping absent values unknown."""
    strings = series.astype("string").str.strip().str.lower()
    mapped = strings.map({"true": 1.0, "false": 0.0, "1": 1.0, "0": 0.0,
                          "1.0": 1.0, "0.0": 0.0})
    return mapped.astype(float)


def load_evaluation(path: Path) -> tuple[pd.DataFrame, dict]:
    data = pd.read_csv(path)
    required = set(ROW_KEY + ["split", "method", "mae"])
    # A missing role is kept explicit, never silently classified as development.
    if "role" not in data:
        data["role"] = "unspecified"
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Evaluation table is missing columns: {sorted(missing)}")
    total_rows = len(data)
    data = data.loc[data["split"].eq("test")].copy()
    if data.empty:
        raise ValueError("No test rows: refusing to substitute validation results")
    for column in ["dataset", "role", "scenario", "stream_id", "method", "seed"]:
        if data[column].isna().any():
            raise ValueError(f"Missing identifier in {column}")
        data[column] = data[column].astype(str)
    data["origin"] = pd.to_datetime(data["origin"], errors="raise", utc=True).dt.tz_convert(None).dt.normalize()
    for column in ["lag", "horizon"]:
        numeric = pd.to_numeric(data[column], errors="raise")
        if not np.isfinite(numeric).all() or (numeric % 1 != 0).any():
            raise ValueError(f"{column} must contain finite integer days")
        data[column] = numeric.astype(int)
    if (data["lag"] < 0).any() or (data["horizon"] < 1).any():
        raise ValueError("Reporting lag must be nonnegative and horizon positive")
    if data.duplicated(ROW_KEY + ["method"]).any():
        examples = data.loc[data.duplicated(ROW_KEY + ["method"], keep=False), ROW_KEY + ["method"]].head()
        raise ValueError(f"Duplicate method/origin rows would invalidate pairing:\n{examples}")
    numeric_columns = ["mae", "mae_proxy", "mae_interval", "n_targets", "n_exact", "staleness", "n_feedback", "n_unique_feedback", "retained_per_week", "weight_entropy"]
    for column in numeric_columns:
        if column in data:
            data[column] = finite_numeric(data[column])
    if (data["mae"].dropna() < 0).any():
        raise ValueError("MAE cannot be negative")
    for column in ["actual_rise", "predicted_rise", "trend_valid"]:
        if column in data:
            data[column] = boolean_values(data[column])
    audit = {
        "input_rows": total_rows, "test_rows": len(data),
        "ignored_non_test_rows": total_rows - len(data),
        "test_nonfinite_mae_rows": int(data["mae"].isna().sum()),
        "first_test_origin": str(data["origin"].min().date()),
        "last_test_origin": str(data["origin"].max().date()),
        "methods": sorted(data["method"].unique().tolist()),
        "datasets": sorted(data["dataset"].unique().tolist()),
    }
    return data, audit


def expand_analysis_groups(data: pd.DataFrame) -> pd.DataFrame:
    """Expose separate roles, CDC pooled roles, and a declared coverage check.

    Coverage counts distinct forecast-origin dates with an exact target, using
    target availability rather than a particular method's prediction quality.
    Repeated mask seeds never increase the number of supported origin dates.
    """
    pieces = [data.copy()]
    for dataset, group in data.groupby("dataset", observed=True):
        if "all" not in set(group["role"]) and (group["role"].nunique() > 1 or any(name in dataset.lower() for name in ["cdc", "nwss"])):
            pool = group.copy()
            pool["role"] = "all"
            pieces.append(pool)
    expanded = pd.concat(pieces, ignore_index=True)
    expanded["coverage"] = "all_sites"
    sensitivity = []
    for _, group in expanded.groupby(SOURCE_GROUP, observed=True):
        supported = group.loc[group["n_exact"].gt(0)] if "n_exact" in group else group.loc[group["mae"].notna()]
        counts = supported.groupby("stream_id", observed=True)["origin"].nunique()
        eligible = set(counts.index[counts >= 10])
        subset = group.loc[group["stream_id"].isin(eligible)].copy()
        if not subset.empty:
            subset["coverage"] = "at_least_10_exact_origins"
            sensitivity.append(subset)
    return pd.concat([expanded, *sensitivity], ignore_index=True)


def site_macro(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Return one row per site after equal averaging of its seed means."""
    means = frame.groupby(["stream_id", "seed"], observed=True)[columns].mean()
    return means.groupby(level="stream_id", observed=True).mean()


def classification_metrics(group: pd.DataFrame, prefix: str = "") -> dict:
    """Keep macro conditional rates distinct from pooled repeated-row rates."""
    keys = ["stream_id", "seed"]
    all_counts = group.groupby(keys, observed=True).size().rename("n_forecasts")
    valid = group.loc[group["trend_valid"].eq(1) & group["actual_rise"].notna() & group["predicted_rise"].notna()].copy()
    valid["tp"] = (valid["actual_rise"].eq(1) & valid["predicted_rise"].eq(1)).astype(int)
    valid["fp"] = (valid["actual_rise"].eq(0) & valid["predicted_rise"].eq(1)).astype(int)
    valid["fn"] = (valid["actual_rise"].eq(1) & valid["predicted_rise"].eq(0)).astype(int)
    valid["tn"] = (valid["actual_rise"].eq(0) & valid["predicted_rise"].eq(0)).astype(int)
    counts = valid.groupby(keys, observed=True)[["tp", "fp", "fn", "tn"]].sum().reindex(all_counts.index, fill_value=0)
    counts["n_forecasts"] = all_counts
    counts["n_valid"] = counts[["tp", "fp", "fn", "tn"]].sum(axis=1)

    def rates(table):
        denominators = {
            "precision": (table["tp"], table["tp"] + table["fp"]),
            "recall": (table["tp"], table["tp"] + table["fn"]),
            "specificity": (table["tn"], table["tn"] + table["fp"]),
            "f1": (2 * table["tp"], 2 * table["tp"] + table["fp"] + table["fn"]),
            "prevalence": (table["tp"] + table["fn"], table["n_valid"]),
            "accuracy": (table["tp"] + table["tn"], table["n_valid"]),
            "coverage": (table["n_valid"], table["n_forecasts"]),
        }
        return pd.DataFrame({key: numerator / denominator.replace(0, np.nan)
                             for key, (numerator, denominator) in denominators.items()})

    metrics = rates(counts)
    result = {f"n_valid_{prefix}rows": len(valid)}
    for metric in metrics:
        per_site = metrics[metric].groupby(level="stream_id").mean()
        result[f"site_macro_{prefix}{metric}"] = per_site.mean()
        result[f"n_sites_defined_{prefix}{metric}"] = int(per_site.notna().sum())
        result[f"n_site_seeds_defined_{prefix}{metric}"] = int(metrics[metric].notna().sum())
    totals = counts.sum().to_frame().T
    for metric, value in rates(totals).iloc[0].items():
        result[f"pooled_{prefix}{metric}"] = value
    for count in ["tp", "fp", "fn", "tn"]:
        result[f"pooled_{prefix}{count}"] = int(totals[count].iloc[0])
    return result


def build_summary(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    available = [c for c in ["mae", "mae_proxy", "mae_interval", "staleness", "n_feedback", "n_unique_feedback", "retained_per_week", "weight_entropy"] if c in data]
    for values, group in data.groupby(GROUP + ["method"], observed=True, sort=True):
        row = dict(zip(GROUP + ["method"], values))
        reduced = site_macro(group, available)
        for column in available:
            row[f"site_macro_{column}"] = reduced[column].mean()
        row.update({
            "n_sites": group["stream_id"].nunique(),
            "n_sites_finite_mae": int(reduced["mae"].notna().sum()),
            "n_site_seed_groups": len(group[["stream_id", "seed"]].drop_duplicates()),
            "n_forecast_rows": len(group),
            "n_finite_mae_rows": int(group["mae"].notna().sum()),
            "n_calendar_origins": group["origin"].nunique(),
        })
        exact_rows = group.loc[group["n_exact"].gt(0)] if "n_exact" in group else group.loc[group["mae"].notna()]
        support = exact_rows.groupby("stream_id", observed=True)["origin"].nunique().reindex(group["stream_id"].unique(), fill_value=0)
        row.update({"n_site_origins_with_exact_target": int(support.sum()),
                    "min_exact_origins_per_site": int(support.min()),
                    "median_exact_origins_per_site": float(support.median()),
                    "max_exact_origins_per_site": int(support.max()),
                    "n_sites_fewer_than_10_exact_origins": int((support < 10).sum())})
        if "n_targets" in group and "n_exact" in group:
            # These are scoring opportunities, not independent measurements.
            row["n_target_evaluations_across_origins_and_seeds"] = group["n_targets"].sum()
            row["n_exact_target_evaluations_across_origins_and_seeds"] = group["n_exact"].sum()
        if {"actual_rise", "predicted_rise", "trend_valid"}.issubset(group.columns):
            row.update(classification_metrics(group, prefix="trend_"))
        rows.append(row)
    return pd.DataFrame(rows).sort_values(GROUP + ["site_macro_mae", "method"], na_position="last").reset_index(drop=True)


def load_threshold_data(path: Path, primary: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Read separate threshold labels, or use main-file labels when absent."""
    if path.exists():
        data = pd.read_csv(path)
        if "role" not in data:
            data["role"] = "unspecified"
        required = set(ROW_KEY + ["split", "method", "threshold", "actual_rise", "predicted_rise", "trend_valid"])
        missing = required - set(data)
        if missing:
            raise ValueError(f"Threshold table missing columns: {sorted(missing)}")
        data = data.loc[data["split"].eq("test")].copy()
        for column in ["dataset", "role", "scenario", "stream_id", "method", "seed"]:
            if data[column].isna().any():
                raise ValueError(f"Threshold table has missing identifier: {column}")
            data[column] = data[column].astype(str)
        data["origin"] = pd.to_datetime(data["origin"], errors="raise", utc=True).dt.tz_convert(None).dt.normalize()
        for column in ["lag", "horizon", "threshold"]:
            data[column] = pd.to_numeric(data[column], errors="raise")
            if not np.isfinite(data[column]).all():
                raise ValueError(f"Threshold table has nonfinite {column}")
        for column in ["actual_rise", "predicted_rise", "trend_valid"]:
            data[column] = boolean_values(data[column])
        if data.duplicated(ROW_KEY + ["method", "threshold"]).any():
            raise ValueError("Duplicate method/origin/threshold rows")
        if "n_exact" not in data and "n_exact" in primary:
            data = data.merge(primary[ROW_KEY + ["method", "n_exact"]], on=ROW_KEY + ["method"], how="left", validate="many_to_one")
            if data["n_exact"].isna().any():
                raise ValueError("Threshold rows could not be matched to primary target-coverage records")
        if "n_exact" in data:
            data["n_exact"] = finite_numeric(data["n_exact"])
        meta = {"source": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    else:
        data = primary.copy()
        if "threshold" not in data:
            data["threshold"] = 0.25
        meta = {"source": "Main evaluation labels; separate threshold file absent", "sha256": None}
    return data, meta


def build_classification_summary(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if not {"actual_rise", "predicted_rise", "trend_valid", "threshold"}.issubset(data.columns):
        return pd.DataFrame()
    # Expand each threshold independently to make the support rule explicit.
    for threshold, threshold_group in data.groupby("threshold", observed=True):
        expanded = expand_analysis_groups(threshold_group)
        for values, group in expanded.groupby(GROUP + ["method"], observed=True, sort=True):
            row = dict(zip(GROUP + ["method"], values))
            row.update({"threshold": threshold, "n_sites": group["stream_id"].nunique(),
                        "n_forecast_rows": len(group), "n_site_seed_groups": len(group[["stream_id", "seed"]].drop_duplicates()),
                        "n_calendar_origins": group["origin"].nunique()})
            row.update(classification_metrics(group))
            rows.append(row)
    return pd.DataFrame(rows)


def paired_rows(group: pd.DataFrame, candidate: str, baseline: str) -> tuple[pd.DataFrame, dict]:
    keys = ["stream_id", "seed", "origin"]
    a = group.loc[group["method"].eq(candidate), keys + ["mae"]].rename(columns={"mae": "candidate_mae"})
    b = group.loc[group["method"].eq(baseline), keys + ["mae"]].rename(columns={"mae": "baseline_mae"})
    paired = a.merge(b, on=keys, how="inner", validate="one_to_one")
    common_rows = len(paired)
    paired = paired.loc[np.isfinite(paired["candidate_mae"]) & np.isfinite(paired["baseline_mae"])].copy()
    paired["difference"] = paired["candidate_mae"] - paired["baseline_mae"]
    counts = {"n_candidate_rows": len(a), "n_baseline_rows": len(b),
              "n_common_rows": common_rows, "n_finite_pairs": len(paired),
              "n_nonfinite_common_pairs": common_rows - len(paired)}
    return paired, counts


def synchronized_bootstrap(paired: pd.DataFrame, block_weeks: int, draws: int, rng: np.random.Generator) -> dict:
    """Two-stage cluster/circular-block bootstrap of site-macro paired difference.

    Sites are sampled with replacement. A single calendar-week resampling is
    shared across every site and seed in each draw, preserving common epidemic
    shocks. All seed replicates of a site remain together and are averaged.
    A draw is invalid if any sampled site has a seed with no resampled support.
    This rule prevents silently dropping sparsely supported selected sites.
    """
    if paired.empty:
        return {"ci_low": np.nan, "ci_high": np.nan, "bootstrap_valid_draws": 0,
                "n_calendar_weeks": 0, "effective_block_weeks": 0}
    work = paired.copy()
    work["week"] = work["origin"].dt.to_period("W-SUN").dt.start_time
    first = work["week"].min()
    n_weeks = int((work["week"].max() - first).days // 7) + 1
    block = min(block_weeks, n_weeks)
    work["week_index"] = ((work["week"] - first).dt.days // 7).astype(int)
    units = work[["stream_id", "seed"]].drop_duplicates().sort_values(["stream_id", "seed"]).reset_index(drop=True)
    units["unit_index"] = np.arange(len(units))
    work = work.merge(units, on=["stream_id", "seed"], validate="many_to_one")
    sums = np.zeros((len(units), n_weeks))
    counts = np.zeros_like(sums)
    np.add.at(sums, (work["unit_index"].to_numpy(), work["week_index"].to_numpy()), work["difference"].to_numpy())
    np.add.at(counts, (work["unit_index"].to_numpy(), work["week_index"].to_numpy()), 1)
    blocks_needed = math.ceil(n_weeks / block)
    starts = rng.integers(0, n_weeks, size=(draws, blocks_needed))
    weeks = ((starts[:, :, None] + np.arange(block)) % n_weeks).reshape(draws, -1)[:, :n_weeks]
    # Count repeated weeks; a sequence can include absent calendar weeks.
    flat = weeks + np.arange(draws)[:, None] * n_weeks
    multiplicity = np.bincount(flat.ravel(), minlength=draws * n_weeks).reshape(draws, n_weeks).astype(float)
    numerator = multiplicity @ sums.T
    denominator = multiplicity @ counts.T
    values = np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=denominator > 0)
    sites = sorted(units["stream_id"].unique())
    site_values = np.empty((draws, len(sites)))
    for i, site in enumerate(sites):
        # np.mean deliberately propagates missing seed support.
        site_values[:, i] = values[:, units["stream_id"].eq(site).to_numpy()].mean(axis=1)
    sampled_sites = rng.integers(0, len(sites), size=(draws, len(sites)))
    scores = site_values[np.arange(draws)[:, None], sampled_sites].mean(axis=1)
    finite = scores[np.isfinite(scores)]
    if len(finite) >= 100:
        low, high = np.quantile(finite, [0.025, 0.975])
    else:
        low, high = np.nan, np.nan
    return {"ci_low": low, "ci_high": high, "bootstrap_valid_draws": len(finite),
            "n_calendar_weeks": n_weeks, "effective_block_weeks": block}


def stable_seed(seed: int, values: tuple) -> int:
    digest = hashlib.sha256(repr((seed, values)).encode()).digest()
    return int.from_bytes(digest[:8], "little")


def build_paired_effects(data: pd.DataFrame, blocks: list[int], draws: int, seed: int) -> pd.DataFrame:
    rows = []
    for values, group in data.groupby(GROUP, observed=True, sort=True):
        for candidate, baseline in COMPARISONS:
            if not {candidate, baseline}.issubset(set(group["method"])):
                continue
            paired, counts = paired_rows(group, candidate, baseline)
            if paired.empty:
                continue
            per_site = site_macro(paired, ["candidate_mae", "baseline_mae", "difference"])
            candidate_mean, baseline_mean, diff = per_site.mean().to_numpy()
            main = dict(zip(GROUP, values))
            main.update(counts)
            main.update({"candidate": candidate, "baseline": baseline,
                         "candidate_site_macro_mae": candidate_mean,
                         "baseline_site_macro_mae": baseline_mean,
                         "paired_difference": diff,
                         "relative_improvement_percent": 100 * (baseline_mean - candidate_mean) / baseline_mean if baseline_mean > 0 else np.nan,
                         "n_sites": len(per_site), "n_sites_candidate_better": int((per_site["difference"] < 0).sum()),
                         "n_site_seed_groups": len(paired[["stream_id", "seed"]].drop_duplicates()),
                         "n_calendar_origins": paired["origin"].nunique()})
            for block in blocks:
                row = {**main, "block_weeks": block, "bootstrap_draws": draws, "ci_level": 0.95}
                rng = np.random.default_rng(stable_seed(seed, (*values, candidate, baseline, block)))
                row.update(synchronized_bootstrap(paired, block, draws, rng))
                rows.append(row)
    return pd.DataFrame(rows)


def target_label(dataset: str) -> str:
    name = dataset.lower()
    if "stanford" in name or "san_jose" in name:
        return "MAE in log10(N/PMMoV)"
    if "cdc" in name or "nwss" in name:
        return "MAE in log10(1 + concentration in copies/L)"
    return "MAE in the dataset's transformed target units"


def short_name(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", str(value)).strip("_")


def selected_methods(methods: set[str]) -> list[str]:
    preferred = ["persistence", "kalman_level", "native_missing", "equal4", "fgr", "equal5", "robust_fgr5"]
    kalman = sorted(m for m in methods if "kalman" in m and ("trend" in m or "linear" in m))
    return [m for m in preferred if m in methods] + kalman[:1]


def make_figures(data: pd.DataFrame, summary: pd.DataFrame, paired: pd.DataFrame, folder: Path) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.2, "savefig.dpi": 180})
    folder.mkdir(parents=True, exist_ok=True)
    paths = []

    def save(fig, stem):
        for suffix in ["png", "svg"]:
            path = folder / f"{stem}.{suffix}"
            fig.savefig(path, bbox_inches="tight")
            paths.append(str(path))
        plt.close(fig)

    main = summary.loc[summary["horizon"].eq(14) & summary["lag"].eq(0) & summary["coverage"].eq("all_sites")]
    for (dataset, role), group in main.groupby(["dataset", "role"], observed=True):
        if role != "all" and "all" in set(main.loc[main["dataset"].eq(dataset), "role"]):
            continue
        stem = f"{short_name(dataset)}_{short_name(role)}_14d_lag0"
        scenarios = [s for s in SCENARIOS if s in set(group["scenario"])]
        scenarios += sorted(set(group["scenario"]) - set(scenarios))
        methods = selected_methods(set(group["method"]))
        if not methods:
            continue
        fig, ax = plt.subplots(figsize=(8.2, 4.5))
        for method in methods:
            values = group.loc[group["method"].eq(method)].set_index("scenario")["site_macro_mae"].reindex(scenarios)
            ax.plot(range(len(scenarios)), values, marker="o", linewidth=1.5, label=LABELS.get(method, method))
        ax.set_xticks(range(len(scenarios)), [LABELS.get(s, s) for s in scenarios])
        ax.set_ylabel(target_label(dataset))
        ax.set_title(f"{dataset} | {role} | 14-day forecasts, assumed lag 0 days")
        ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False, fontsize=9)
        fig.text(0.01, 0.01, "Equal site weights; seed means averaged within sites. Sampling conditions are categorical.", fontsize=8)
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        save(fig, f"error_by_sampling_{stem}")

        if not paired.empty:
            effect = paired.loc[paired["dataset"].eq(dataset) & paired["role"].eq(role) & paired["coverage"].eq("all_sites") & paired["horizon"].eq(14) & paired["lag"].eq(0) & paired["block_weeks"].eq(8)].copy()
            if len(effect):
                effect["scenario_order"] = effect["scenario"].map({s: i for i, s in enumerate(scenarios)})
                effect = effect.sort_values(["candidate", "baseline", "scenario_order"])
                fig, ax = plt.subplots(figsize=(8.2, max(3.7, 0.42 * len(effect) + 1.5)))
                labels = []
                for i, (_, row) in enumerate(effect.iterrows()):
                    color = "#146B8C" if row["candidate"] == "fgr" else "#A65D16"
                    if np.isfinite(row["ci_low"]) and np.isfinite(row["ci_high"]):
                        ax.plot([row["ci_low"], row["ci_high"]], [i, i], color=color, linewidth=2)
                    ax.scatter(row["paired_difference"], i, color=color, s=28, zorder=3)
                    labels.append(f"{row['candidate']} vs {row['baseline']} | {LABELS.get(row['scenario'], row['scenario'])}")
                ax.axvline(0, color="#777777", linewidth=1)
                ax.set_yticks(range(len(effect)), labels)
                ax.invert_yaxis()
                ax.set_xlabel("Candidate MAE minus baseline MAE (negative favors candidate)\n" + target_label(dataset))
                ax.set_title(f"{dataset} | {role} | paired 14-day forecast errors")
                uncertainty = "single-site temporal uncertainty" if effect["n_sites"].max() == 1 else "sites + synchronized calendar blocks"
                fig.text(0.01, 0.01, f"95% percentile intervals: {uncertainty}, 8-week blocks; no multiple-comparison adjustment.", fontsize=8)
                fig.tight_layout(rect=(0, 0.04, 1, 1))
                save(fig, f"paired_effects_{stem}")

        if "staleness" in data:
            raw = data.loc[data["dataset"].eq(dataset) & data["role"].eq(role) & data["coverage"].eq("all_sites") & data["horizon"].eq(14) & data["lag"].eq(0) & data["method"].isin(methods) & data["staleness"].notna()].copy()
            bins = [-0.01, 2, 6, 13, 20, np.inf]
            names = ["0-2", "3-6", "7-13", "14-20", "21+"]
            raw["staleness_bin"] = pd.cut(raw["staleness"], bins=bins, labels=names)
            if not raw.empty:
                fig, axes = plt.subplots(1, len(scenarios), figsize=(4.1 * len(scenarios), 4.0), squeeze=False, sharey=True)
                for ax, scenario in zip(axes[0], scenarios):
                    condition = raw.loc[raw["scenario"].eq(scenario)]
                    for method in methods:
                        records = []
                        for age, subset in condition.loc[condition["method"].eq(method)].groupby("staleness_bin", observed=True):
                            reduced = site_macro(subset, ["mae"])
                            records.append((str(age), reduced["mae"].mean()))
                        if records:
                            points = dict(records)
                            ax.plot(range(len(names)), [points.get(n, np.nan) for n in names], marker="o", label=LABELS.get(method, method), linewidth=1.3)
                    ax.set_xticks(range(len(names)), names)
                    ax.set_xlabel("Days since latest available sample")
                    ax.set_title(LABELS.get(scenario, scenario))
                axes[0, 0].set_ylabel(target_label(dataset))
                handles, legend_labels = [], []
                for ax in axes[0]:
                    h, l = ax.get_legend_handles_labels()
                    for handle, label in zip(h, l):
                        if label not in legend_labels:
                            handles.append(handle)
                            legend_labels.append(label)
                fig.legend(handles, legend_labels, loc="lower center", ncol=3, fontsize=8, frameon=False)
                fig.suptitle(f"{dataset} | {role} | 14-day error by sample age (descriptive)")
                fig.tight_layout(rect=(0, 0.20, 1, 0.94))
                save(fig, f"error_by_staleness_{stem}")
    return paths


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "results/evaluation.csv.gz")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--threshold-input", type=Path, help="Default: threshold_sensitivity.csv.gz beside the main input")
    parser.add_argument("--bootstrap-draws", type=int, default=2000)
    parser.add_argument("--block-weeks", type=int, nargs="+", default=[8, 4, 13])
    parser.add_argument("--seed", type=int, default=8803)
    parser.add_argument("--skip-plots", action="store_true")
    args = parser.parse_args()
    if args.bootstrap_draws < 100 or any(x < 1 for x in args.block_weeks):
        parser.error("Use at least 100 bootstrap draws and positive block lengths")
    data, audit = load_evaluation(args.input)
    analysis_data = expand_analysis_groups(data)
    summary = build_summary(analysis_data)
    paired = build_paired_effects(analysis_data, list(dict.fromkeys(args.block_weeks)), args.bootstrap_draws, args.seed)
    thresholds, threshold_meta = load_threshold_data(args.threshold_input or args.input.parent / "threshold_sensitivity.csv.gz", data)
    classification = build_classification_summary(thresholds)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output_dir / "summary.csv", index=False)
    paired.to_csv(args.output_dir / "paired_effects.csv", index=False)
    classification.to_csv(args.output_dir / "classification_summary.csv", index=False)
    figures = [] if args.skip_plots else make_figures(analysis_data, summary, paired, args.output_dir / "figures")
    warnings = []
    if (summary.loc[summary["coverage"].eq("all_sites"), "n_sites_fewer_than_10_exact_origins"] > 0).any():
        warnings.append("Main estimates include sites with fewer than ten exact-evaluable origin dates; consult the separately labelled coverage sensitivity and support counts.")
    if paired.empty:
        warnings.append("No finite matched comparisons for the requested method pairs.")
    else:
        if (paired["n_sites"] < 2).any():
            warnings.append("Single-site intervals describe within-site temporal uncertainty only, not cross-site generalization.")
        if (paired["bootstrap_valid_draws"] < 0.8 * args.bootstrap_draws).any():
            warnings.append("Some comparisons retain fewer than 80% of bootstrap draws due to unsupported sampled site/seed histories.")
        if (paired["n_calendar_weeks"] < 2 * paired["block_weeks"]).any():
            warnings.append("Some series span fewer than two requested blocks; long-block intervals may be unstable or degenerate.")
    report = {
        "input": str(args.input.resolve()),
        "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "audit": audit,
        "aggregation": "Mean finite test-origin MAE per site/seed, mean seed means per site, equal mean sites; datasets and roles separate, with an additional all-role CDC estimate.",
        "coverage_sensitivity": "all_sites is primary; at_least_10_exact_origins restricts each condition to sites with at least ten distinct test origin dates having an exact target. Repeated seeds/methods do not increase support. This is a labelled retrospective coverage sensitivity, not the original cohort definition.",
        "secondary_errors": "mae_interval and mae_proxy are summarized separately when supplied; neither replaces exact-target MAE in paired comparisons.",
        "count_interpretation": "Target evaluation totals can repeat a measurement across horizons, origins and seeds; they are not independent observations.",
        "paired_difference": "Candidate minus baseline on identically keyed origins with jointly finite MAE; negative favors candidate.",
        "bootstrap": {"draws": args.bootstrap_draws, "blocks_weeks": args.block_weeks, "primary_block_weeks": 8,
                      "seed": args.seed, "interval": "95% percentile, no multiplicity correction",
                      "procedure": "Sites sampled with replacement and a shared circular calendar-week block sample across all sites and seeds; seeds are not independent resampling units.",
                      "unsupported_draws": "A draw is discarded if any sampled site has a seed without resampled observations; fewer than 100 valid draws yields no interval."},
        "trend_metrics": "Per-site/seed confusion counts give precision, recall, specificity, F1, prevalence, accuracy and coverage; average defined seed metrics then sites. Zero denominators are undefined, not zero. Separately labelled pooled rates are descriptive repeated-row ratios, not independent observations. Coverage includes invalid-label origins in its denominator.",
        "threshold_source": threshold_meta,
        "plots": {"horizon_days": 14, "assumed_reporting_lag_days": 0,
                  "staleness": "Descriptive, within each sampling scenario; site/seed composition can vary across age bins."},
        "warnings": warnings, "summary": summary.to_dict(orient="records"),
        "paired_effects": paired.to_dict(orient="records"),
        "classification": classification.to_dict(orient="records"), "figures": figures,
    }
    (args.output_dir / "analysis.json").write_text(json.dumps(json_safe(report), indent=2, allow_nan=False) + "\n")
    print(json.dumps({"summary_rows": len(summary), "paired_effect_rows": len(paired), "classification_rows": len(classification),
                      "figure_files": len(figures), "warnings": warnings}))


if __name__ == "__main__":
    main()
