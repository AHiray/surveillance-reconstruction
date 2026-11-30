#!/usr/bin/env python3
"""Compare fixed context windows without fitting or selecting a winner.

Reads scored rows only. Common-origin comparisons preserve the original
site/phase macro weighting. Bootstrap intervals resample sites as clusters;
they describe this exploratory sample and are not independent validation.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "results" / "context_sensitivity"
CONTEXTS = (28, 56, 112, 256)
GROUP = ["cohort", "dataset", "scenario", "method"]
KEY = GROUP + ["seed", "stream_id", "origin"]
LABELS = {"fgr4": "FGR", "equal4": "Equal four",
          "chronos_missing": "Chronos, missing values", "kalman": "Local-level Kalman",
          "persistence": "Persistence", "static_diverse": "Fixed MAE blend",
          "shrunk_unique": "Shrinkage blend", "bias_diverse": "Bias-corrected blend",
          "utility_diverse": "Locked utility blend"}
DISPLAY_METHODS = ("fgr4", "chronos_missing", "kalman", "utility_diverse")


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def macro(frame, value):
    if frame.empty:
        return float("nan")
    return float(frame.groupby(["stream_id", "seed"], observed=True)[value].mean()
                 .groupby("stream_id", observed=True).mean().mean())


def alarms(frame, threshold):
    valid = frame.loc[frame.trend_valid].copy()
    valid["alarm"] = (valid.risk_ratio > threshold).astype(float)
    pos, neg = valid[valid.actual_rise == 1], valid[valid.actual_rise == 0]
    return dict(sensitivity=macro(pos, "alarm"), fpr=macro(neg, "alarm"),
                positive_sites=int(pos.stream_id.nunique()), negative_sites=int(neg.stream_id.nunique()),
                positives=len(pos), negatives=len(neg))


def load_rows(path):
    frame = pd.read_csv(path, dtype={"stream_id": str})
    required = set(KEY + ["context_days", "mae", "trend_valid", "actual_rise", "risk_ratio"])
    if missing := required - set(frame):
        raise ValueError(f"Missing scored columns: {sorted(missing)}")
    if "split" in frame and not frame.split.eq("test").all():
        raise ValueError("Sensitivity summaries require test rows only")
    values = frame.trend_valid.astype(str).str.lower()
    if not values.isin(["true", "false", "1", "0"]).all():
        raise ValueError("Invalid trend-valid boolean")
    frame["trend_valid"] = values.isin(["true", "1"])
    if not np.isfinite(frame.mae).all() or (frame.mae < 0).any():
        raise ValueError("Nonfinite or negative MAE")
    if frame.duplicated(KEY + ["context_days"]).any():
        raise ValueError("Duplicate method/origin/context scores")
    if set(frame.context_days) != set(CONTEXTS):
        raise ValueError("Expected exactly 28,56,112,256 day contexts")
    # Evaluator truth must not depend on forecasting context.
    for column in ("trend_valid", "actual_rise", "n_targets"):
        if column in frame and (frame.groupby(KEY, observed=True)[column].nunique(dropna=False) > 1).any():
            raise ValueError(f"Context-dependent evaluator labels: {column}")
    counts = frame.groupby(KEY, observed=True).context_days.transform("nunique")
    return frame, frame.loc[counts == len(CONTEXTS)].copy()


def summarize(frame, sample, selection):
    rows, sites = [], []
    for key, f in frame.groupby(GROUP + ["context_days"], observed=True, sort=True):
        cohort, dataset, scenario, method, context = key
        calibration = selection[f"{dataset}|{scenario}"][method]["calibration"]
        threshold = calibration["threshold"]
        value = float("inf") if threshold == "infinity" else float(threshold)
        if "alarm_threshold" in f:
            saved = f.alarm_threshold.map(lambda x: float("inf") if str(x) == "infinity" else float(x))
            if not saved.eq(value).all():
                raise ValueError("Scored rows disagree with frozen alarm threshold")
        base = dict(zip(GROUP + ["context_days"], key), sample=sample,
                    threshold=threshold, calibration_available=calibration["available"])
        for site, g in [(None, f), *list(f.groupby("stream_id", observed=True, sort=True))]:
            record = dict(base, mae=macro(g, "mae"), sites=int(g.stream_id.nunique()),
                          origins=len(g), trend_origins=int(g.trend_valid.sum()),
                          trend_coverage=float(g.trend_valid.mean()))
            if "signed_error" in g:
                record["signed_error"] = macro(g, "signed_error")
            for label, t in (("raw", 1.25), ("cal", value)):
                record.update({f"{label}_{k}": v for k, v in alarms(g, t).items()})
            if site is None:
                rows.append(record)
            else:
                sites.append(dict(record, stream_id=site))
    return rows, sites


def compare(common, repetitions=10000, sample="common", contexts=CONTEXTS):
    """Paired site-level MAE differences; negative favors candidate context."""
    rows = []
    for key, f in common.groupby(GROUP, observed=True, sort=True):
        pivot = f.pivot(index=["stream_id", "seed", "origin"], columns="context_days", values="mae")
        if set(pivot.columns) != set(contexts):
            raise ValueError("Comparison rows do not match the requested context set")
        if pivot.isna().any().any():
            raise ValueError("Common-origin comparison unexpectedly has missing contexts")
        for candidate, reference in ((28, 256), (56, 256), (112, 256), (56, 112)):
            if candidate not in contexts or reference not in contexts:
                continue
            differences = pivot[candidate] - pivot[reference]
            by_site = differences.groupby(level=["stream_id", "seed"]).mean().groupby(level="stream_id").mean()
            site_reference = pivot[reference].groupby(level=["stream_id", "seed"]).mean().groupby(level="stream_id").mean()
            seed_text = json.dumps([*key, candidate, reference])
            rng = np.random.default_rng(int.from_bytes(hashlib.sha256(seed_text.encode()).digest()[:8], "little"))
            values = by_site.to_numpy()
            if len(values) >= 2:
                draws = values[rng.integers(0, len(values), size=(repetitions, len(values)))].mean(axis=1)
                low, high = np.quantile(draws, [0.025, 0.975])
            else:
                low = high = float("nan")
            delta = float(values.mean())
            rows.append(dict(zip(GROUP, key), sample=sample, candidate_days=candidate,
                             reference_days=reference, paired_origins=len(pivot), sites=len(values),
                             mae_difference=delta, ci95_lower=low, ci95_upper=high,
                             relative_mae_change_percent=100 * delta / site_reference.mean(),
                             sites_candidate_lower_mae=int((values < 0).sum()),
                             bootstrap_repetitions=repetitions if len(values) >= 2 else 0))
    return pd.DataFrame(rows)


def coverage_summary(path):
    frame = pd.read_csv(path, dtype={"stream_id": str})
    key = ["cohort", "dataset", "scenario", "seed", "stream_id", "context_days"]
    if frame.duplicated(key).any():
        raise ValueError("Duplicate coverage entries")
    if (frame.eligible_test_origins > frame.baseline_test_origins).any():
        raise ValueError("Sensitivity eligibility exceeds original calendar")
    keys = ["cohort", "dataset", "scenario", "context_days"]
    result = frame.groupby(keys, observed=True).agg(
        sites=("stream_id", "nunique"), baseline_test_origins=("baseline_test_origins", "sum"),
        eligible_test_origins=("eligible_test_origins", "sum")).reset_index()
    result["eligible_fraction"] = result.eligible_test_origins / result.baseline_test_origins.replace(0, np.nan)
    return result


def number(value, digits=4):
    return "—" if pd.isna(value) else f"{value:.{digits}f}"


def write_tables(out, summaries, comparisons, coverage):
    lines = ["# Context-length sensitivity", "",
             "Exploratory comparison of 28, 56, 112 and 256 calendar days. All method input histories vary together. "
             "The 14-day forecast horizon, zero assumed reporting lag, sampling phases, model, method parameters, "
             "84-day feedback window, 14-day trend baseline and original calibrated alarm thresholds remain fixed. "
             "No context-specific tuning is performed. Oregon has already been inspected and is not a new confirmation.", "",
             "MAE is averaged over origins within phase, phases within site, then sites. "
             "The following weekly tables use only origins scored at every context length. "
             "Sensitivities and false-positive rates (FPR) are percentages. Raw alarms use a common ratio threshold of 1.25; "
             "calibrated alarms use each method's original frozen threshold. "
             "CDC/Oregon and Swiss errors use log10(1+C); San José uses log10(N/PMMoV), so their magnitudes should not be pooled.", ""]
    common = summaries[(summaries["sample"] == "common") & (summaries.scenario == "weekly")]
    for (cohort, dataset), group in common.groupby(["cohort", "dataset"], sort=True):
        lines += [f"## {cohort} · {dataset} · weekly", "",
                  "| Method | Days | MAE | Raw sensitivity | Raw FPR | Frozen sensitivity | Frozen FPR | Threshold |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for method in DISPLAY_METHODS:
            for row in group[group.method == method].sort_values("context_days").itertuples():
                lines.append(f"| {LABELS[method]} | {row.context_days} | {number(row.mae)} | "
                             f"{number(100*row.raw_sensitivity, 2)} | {number(100*row.raw_fpr, 2)} | "
                             f"{number(100*row.cal_sensitivity, 2)} | {number(100*row.cal_fpr, 2)} | {row.threshold} |")
        if len(group):
            row = group.iloc[0]
            lines += ["", f"Support: {int(row.sites)} sites; {int(row.origins)} scored origin/phase rows per method/context; "
                      f"{int(row.trend_origins)} have an evaluable rise label.", ""]
        selected = comparisons[(comparisons["sample"] == "common") &
                               (comparisons.cohort == cohort) & (comparisons.dataset == dataset) &
                               (comparisons.scenario == "weekly") & comparisons.method.isin(DISPLAY_METHODS)]
        lines += ["| Method | Candidate − reference days | Paired MAE difference | Descriptive 95% site-bootstrap interval |",
                  "|---|---:|---:|---:|"]
        for row in selected.itertuples():
            interval = (f"[{number(row.ci95_lower)}, {number(row.ci95_upper)}]" if row.sites >= 2
                        else "Not estimated: one site")
            lines.append(f"| {LABELS[row.method]} | {row.candidate_days} − {row.reference_days} | "
                         f"{number(row.mae_difference)} | {interval} |")
        lines += ["", "Negative differences favor the candidate. Intervals resample sites with all phases and origins retained together; "
                  "they do not establish independent confirmation or account for selecting a winner from multiple comparisons.", ""]
    lines += ["## Secondary comparison without the 28-day eligibility restriction", "",
              "The primary comparison above requires every origin to support all four histories. "
              "That can favor well-sampled dates, especially during outages. This secondary analysis "
              "uses the larger intersection of 56, 112 and 256 days. It excludes 28 days entirely "
              "and changes no model settings. The compact table shows weekly 56-versus-112-day differences; "
              "all scenarios and comparisons against 256 are retained in the CSV files under sample `common_56plus`.", "",
              "| Cohort | Dataset | Method | Sites | Paired origin/phase rows | MAE: 56 − 112 days | Descriptive 95% interval |",
              "|---|---|---|---:|---:|---:|---:|"]
    selected = comparisons[(comparisons["sample"] == "common_56plus") &
                           (comparisons.scenario == "weekly") & (comparisons.candidate_days == 56) &
                           (comparisons.reference_days == 112) & comparisons.method.isin(DISPLAY_METHODS)]
    for row in selected.itertuples():
        interval = (f"[{number(row.ci95_lower)}, {number(row.ci95_upper)}]" if row.sites >= 2
                    else "Not estimated: one site")
        lines.append(f"| {row.cohort} | {row.dataset} | {LABELS[row.method]} | {row.sites} | "
                     f"{row.paired_origins} | {number(row.mae_difference)} | {interval} |")
    lines.append("")
    lines += ["## Forecast availability", "",
              "Counts include sampling phases. Eligibility requires at least three actual visible observations in the selected history "
              "and the original staleness rule. These are forecast opportunities before exact-target scoring; "
              "coverage loss is separate from accuracy on common origins.", "",
              "| Cohort | Dataset | Scenario | Days | Eligible origins / original 256-day calendar | Available (%) |",
              "|---|---|---|---:|---:|---:|"]
    for row in coverage.itertuples():
        lines.append(f"| {row.cohort} | {row.dataset} | {row.scenario} | {row.context_days} | "
                     f"{row.eligible_test_origins} / {row.baseline_test_origins} | {number(100*row.eligible_fraction, 1)} |")
    lines += ["", "All nine methods, every scenario, four-way common, 56-plus common and all-available origin summaries, "
              "per-site results and paired comparisons are in the adjacent CSV files. "
              "All-available scores describe each context's service coverage and are not a matched accuracy comparison.", ""]
    (out / "tables.md").write_text("\n".join(lines))


def plot_diagnostics(out, summaries, coverage):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = [("original", "cdc", "Original CDC sites"),
              ("original", "stanford", "San José: one site"),
              ("original", "swiss", "Swiss plants"),
              ("oregon", "cdc", "Oregon: inspected sites")]
    colors = {"fgr4": "#9a5b1b", "chronos_missing": "#8c6bb1",
              "kalman": "#237d64", "utility_diverse": "#2865a6"}
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 7), constrained_layout=True)
    for ax, (cohort, dataset, title) in zip(axes.flat, groups):
        frame = summaries[(summaries["sample"] == "common") & (summaries.cohort == cohort) &
                          (summaries.dataset == dataset) & (summaries.scenario == "weekly")]
        for method in DISPLAY_METHODS:
            f = frame[frame.method == method].sort_values("context_days")
            ax.plot(f.context_days, f.mae, "o-", color=colors[method], label=LABELS[method], lw=1.8, ms=4)
        support = (f" · {int(frame.iloc[0].origins)} paired rows" if len(frame) else " · no paired data")
        ax.set_title(title + support, fontsize=10)
        ax.set_xticks(CONTEXTS)
        ax.set_xlabel("History (calendar days)")
        transform = "log10(N/PMMoV)" if dataset == "stanford" else "log10(1+C)"
        ax.set_ylabel(f"MAE on {transform}")
        ax.grid(axis="y", alpha=.22)
        ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=4, fontsize=9, frameon=False)
    fig.suptitle("Weekly sampling: accuracy on the same origins at every history length\n"
                 "Fixed method settings; 14-day forecasts; separate error scales by dataset", fontsize=12)
    for suffix in ("png", "pdf"):
        fig.savefig(out / f"context_summary.{suffix}", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.7), constrained_layout=True)
    for ax, (cohort, dataset, title) in zip(axes.flat, groups):
        frame = coverage[(coverage.cohort == cohort) & (coverage.dataset == dataset)]
        for scenario, color in (("native", "#237d64"), ("weekly", "#2865a6"), ("outage", "#b5672a")):
            f = frame[frame.scenario == scenario].sort_values("context_days")
            ax.plot(f.context_days, 100*f.eligible_fraction, "o-", label=scenario.title(), color=color, lw=1.8, ms=4)
        ax.set(title=title, xticks=CONTEXTS, xlabel="History (calendar days)",
               ylabel="Eligible forecast origins (%)", ylim=(0, 103))
        ax.grid(axis="y", alpha=.22)
        ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, fontsize=9, frameon=False)
    fig.suptitle("Availability relative to the original 256-day forecast calendar\n"
                 "At least three actual visible samples required; counts include sampling phases", fontsize=12)
    for suffix in ("png", "pdf"):
        fig.savefig(out / f"context_coverage.{suffix}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--selection", type=Path, default=ROOT / "results" / "ideation" / "refit" / "selection.json")
    args = parser.parse_args()
    source, cover_path = args.out / "origins.csv.gz", args.out / "coverage.csv"
    selection = json.loads(args.selection.read_text())
    all_rows, common = load_rows(source)
    contexts_56plus = (56, 112, 256)
    longer = all_rows.loc[all_rows.context_days.isin(contexts_56plus)].copy()
    longer_counts = longer.groupby(KEY, observed=True).context_days.transform("nunique")
    common_56plus = longer.loc[longer_counts == len(contexts_56plus)].copy()
    rows, sites = [], []
    for sample, frame in (("common", common), ("all_available", all_rows),
                          ("common_56plus", common_56plus)):
        new_rows, new_sites = summarize(frame, sample, selection)
        rows.extend(new_rows)
        sites.extend(new_sites)
    summaries, per_site = pd.DataFrame(rows), pd.DataFrame(sites)
    comparisons = pd.concat([compare(common),
                             compare(common_56plus, sample="common_56plus", contexts=contexts_56plus)],
                            ignore_index=True)
    coverage = coverage_summary(cover_path)
    for name, frame in (("summaries.csv", summaries), ("per_site.csv", per_site),
                        ("comparisons.csv", comparisons), ("coverage_summary.csv", coverage)):
        frame.to_csv(args.out / name, index=False)
    write_tables(args.out, summaries, comparisons, coverage)
    plot_diagnostics(args.out, summaries, coverage)
    manifest = dict(completed_at=datetime.now(timezone.utc).isoformat(),
                    source_sha256=digest(source), coverage_sha256=digest(cover_path),
                    selection_sha256=digest(args.selection), analyzer_sha256=digest(Path(__file__)),
                    contexts=list(CONTEXTS), scored_rows=len(all_rows), common_rows=len(common),
                    common_56plus_rows=len(common_56plus),
                    note="Exploratory; fixed settings, no context selection or recalibration.",
                    files={name: digest(args.out / name) for name in
                           ("summaries.csv", "per_site.csv", "comparisons.csv", "coverage_summary.csv", "tables.md",
                            "context_summary.png", "context_summary.pdf", "context_coverage.png", "context_coverage.pdf")})
    (args.out / "analysis_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Analyzed {len(all_rows)} scored rows; {len(common)} rows on common origins.")


if __name__ == "__main__":
    main()
