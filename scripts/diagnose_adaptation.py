#!/usr/bin/env python3
"""Explain frozen FGR performance without changing or selecting any method.

Reads only saved forecasts, data and frozen validation choices. All hindsight
quantities are evaluator-only diagnostics. No model is trained or tuned here.
"""

from __future__ import annotations

import argparse
from datetime import date
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wastewater_fgr.evaluation import iter_runs, mae, method_predictions, origin_examples
from wastewater_fgr.forecasting import KINDS, digest


SCENARIOS = ["native", "weekly", "outage"]
AGE_BANDS = ["0-3", "4-7", "8-14", "15+"]
METRICS = ["past_future_rank_correlation", "candidate_disagreement", "oracle4_mae",
           "equal4_mae", "fgr_mae", "equal4_signed_regret", "fgr_signed_regret",
           "equal4_minus_fgr", "n_feedback", "n_unique_feedback", "feedback_age",
           "weight_entropy", "normalized_weight_entropy", "past_best_hits_future_best"]


def average_ranks(values):
    """One-based average ranks, preserving exact ties without SciPy."""
    values = np.asarray(values, dtype=float)
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values), dtype=float)
    start = 0
    while start < len(order):
        stop = start + 1
        while stop < len(order) and values[order[stop]] == values[order[start]]:
            stop += 1
        ranks[order[start:stop]] = (start + 1 + stop) / 2
        start = stop
    return ranks


def rank_correlation(past_losses, future_losses):
    """Spearman correlation across candidates; undefined for a constant rank."""
    if not np.isfinite(past_losses).all() or not np.isfinite(future_losses).all():
        return np.nan
    a, b = average_ranks(past_losses), average_ranks(future_losses)
    a, b = a - a.mean(), b - b.mean()
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denominator) if denominator > 0 else np.nan


def age_band(age):
    if age <= 3:
        return "0-3"
    if age <= 7:
        return "4-7"
    if age <= 14:
        return "8-14"
    return "15+"


def collect(datasets, selected):
    rows = []
    for dataset in datasets:
        for run in iter_runs(dataset, lag=0):
            meta, cache = run["meta"], run["cache"]
            if meta["scenario"] not in SCENARIOS:
                continue
            for ex in origin_examples(run):
                if ex["split"] != "test" or ex["horizon"] != 14 or not ex["exact_targets"].any():
                    continue
                i, origin = ex["index"], ex["origin"]
                current = cache["forecasts"][i, :4, :14]
                future_losses = np.array([mae(candidate, ex, run) for candidate in current])
                errors, _, count, unique, latest = ex["stats"]
                rho = rank_correlation(errors[:4], future_losses) if count >= 3 else np.nan
                outputs = method_predictions(run, ex, selected)
                equal_loss = mae(outputs["equal4"][0], ex, run)
                fgr_loss = mae(outputs["fgr"][0], ex, run)
                oracle_loss = float(np.min(future_losses))
                past_best = int(np.argmin(errors[:4])) if count >= 3 else -1
                hit = float(np.isclose(future_losses[past_best], oracle_loss, rtol=1e-6, atol=1e-8)) if np.isfinite(rho) else np.nan
                entropy = outputs["fgr"][1]
                staleness = int(cache["staleness"][i])
                row = dict(dataset=dataset, stream_id=meta["stream_id"], role=run["role"],
                           state=str(run["group"].state.iloc[0]), scenario=meta["scenario"],
                           seed=int(meta["seed"]), origin=date.fromordinal(origin).isoformat(),
                           horizon=14, lag=0, staleness=staleness, staleness_band=age_band(staleness),
                           n_exact_targets=int(ex["exact_targets"].sum()),
                           past_future_rank_correlation=rho, rank_defined=int(np.isfinite(rho)),
                           candidate_disagreement=float(np.mean(np.std(current, axis=0))),
                           oracle4_mae=oracle_loss, equal4_mae=equal_loss, fgr_mae=fgr_loss,
                           equal4_signed_regret=equal_loss - oracle_loss,
                           fgr_signed_regret=fgr_loss - oracle_loss,
                           equal4_minus_fgr=equal_loss - fgr_loss,
                           n_feedback=int(count), n_unique_feedback=int(unique),
                           feedback_age=int(origin - latest) if unique else np.nan,
                           weight_entropy=float(entropy), normalized_weight_entropy=float(entropy / np.log(4)),
                           past_best_hits_future_best=hit,
                           past_best_candidate=KINDS[past_best] if past_best >= 0 else "insufficient_feedback",
                           hindsight_best_candidate=KINDS[int(np.argmin(future_losses))])
                rows.append(row)
    if not rows:
        raise RuntimeError("No eligible lag-0, 14-day test forecasts with exact targets were found")
    return pd.DataFrame(rows)


def macro_summary(frame, grouping):
    """Average origins within seed, seeds within site, then equally across sites."""
    rows = []
    for key, group in frame.groupby(grouping, observed=True, sort=True):
        if not isinstance(key, tuple):
            key = (key,)
        by_seed = group.groupby(["stream_id", "seed"], observed=True)[METRICS].mean()
        by_site = by_seed.groupby(level="stream_id").mean()
        values = by_site.mean()
        row = dict(zip(grouping, key))
        row.update({name: float(values[name]) if np.isfinite(values[name]) else None for name in METRICS})
        row.update(n_sites=int(group.stream_id.nunique()), n_site_seed_groups=len(by_seed),
                   n_origins=len(group), n_rank_defined=int(group.rank_defined.sum()),
                   rank_defined_fraction=float(group.rank_defined.mean()),
                   n_sites_with_defined_rank=int(group.loc[group.rank_defined.eq(1), "stream_id"].nunique()))
        rows.append(row)
    return rows


def make_plot(summary, by_age, output):
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    datasets = sorted({r["dataset"] for r in summary}, key=lambda x: (x != "cdc", x))
    fig, axes = plt.subplots(len(datasets), 3, figsize=(12, 3.7 * len(datasets)), squeeze=False)
    palette = {"blue": "#285D87", "orange": "#BF6939", "gray": "#6F7B83"}
    labels = {"cdc": "CDC: pooled selected sites", "stanford": "Stanford: one-site temporal holdout"}
    for row_index, dataset in enumerate(datasets):
        by_scenario = {r["scenario"]: r for r in summary if r["dataset"] == dataset}
        x = np.arange(len(SCENARIOS))
        correlation = [by_scenario.get(s, {}).get("past_future_rank_correlation", np.nan) for s in SCENARIOS]
        ax = axes[row_index, 0]
        ax.bar(x, [np.nan if c is None else c for c in correlation], color=palette["blue"], width=0.56)
        ax.axhline(0, color=palette["gray"], lw=0.8)
        ax.set(ylim=(-1, 1), xticks=x, xticklabels=SCENARIOS,
               title="Past vs future candidate ranks", ylabel="Mean Spearman correlation")
        ax.text(0, 1.14, labels.get(dataset, dataset), transform=ax.transAxes, fontsize=11, weight="bold")

        ax = axes[row_index, 1]
        opportunity = [by_scenario.get(s, {}).get("equal4_signed_regret", np.nan) for s in SCENARIOS]
        achieved = [by_scenario.get(s, {}).get("equal4_minus_fgr", np.nan) for s in SCENARIOS]
        ax.bar(x - 0.17, opportunity, width=0.32, label="Equal minus hindsight best", color=palette["gray"])
        ax.bar(x + 0.17, achieved, width=0.32, label="Equal minus FGR", color=palette["orange"])
        ax.axhline(0, color=palette["gray"], lw=0.8)
        ax.set(xticks=x, xticklabels=SCENARIOS, title="Hindsight opportunity vs FGR gain",
               ylabel="MAE difference (log scale)")
        ax.legend(frameon=False, fontsize=7, loc="best")

        ax = axes[row_index, 2]
        age_rows = {r["staleness_band"]: r for r in by_age if r["dataset"] == dataset and r["scenario"] == "outage"}
        entropy = [age_rows.get(b, {}).get("normalized_weight_entropy", np.nan) for b in AGE_BANDS]
        ax.plot(np.arange(4), entropy, "o-", color=palette["blue"], lw=1.8)
        ax.axhline(1, color=palette["gray"], lw=0.8, ls="--")
        ax.set(xticks=np.arange(4), xticklabels=AGE_BANDS, ylim=(0, 1.06),
               title="Weight spread during outages",
               xlabel="Days since last retained sample", ylabel="Weight entropy / log(4)")
        for axis in axes[row_index]:
            axis.spines[["top", "right"]].set_visible(False)
            axis.grid(axis="y", color="#E4E8EB", lw=0.6, alpha=0.7)
            axis.set_axisbelow(True)
    fig.suptitle("Why adaptive reconstruction succeeds or fails", fontsize=16, weight="bold", y=0.995)
    fig.text(0.02, 0.01,
             "Descriptive test diagnostics; no retuning. Origins → seeds → equal-weight sites. "
             "Hindsight candidate selection is not deployable and is not a lower bound for mixtures.",
             fontsize=8, color="#45515B")
    fig.tight_layout(rect=(0, 0.055, 1, 0.955), h_pad=3, w_pad=2)
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=["cdc", "stanford"])
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    frozen_path = ROOT / "results" / "frozen_validation_selection.json"
    if not frozen_path.exists():
        raise SystemExit("Frozen validation choices are required; this script never tunes parameters")
    frozen = json.loads(frozen_path.read_text())
    for dataset in args.datasets:
        actual = digest(ROOT / "data" / "processed" / f"{dataset}_observations.csv")
        if frozen.get("data_sha256", {}).get(dataset) != actual:
            raise SystemExit(f"Frozen selection data hash mismatch: {dataset}")
    frame = collect(args.datasets, frozen["selected"])
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "diagnostics.csv"
    frame.to_csv(csv_path, index=False, float_format="%.9g")
    pooled = macro_summary(frame, ["dataset", "scenario"])
    by_role = macro_summary(frame, ["dataset", "role", "scenario"])
    by_age = macro_summary(frame, ["dataset", "scenario", "staleness_band"])
    report = {
        "scope": "Explanatory test-period diagnostics only, lag 0 and horizon 14; no tuning",
        "aggregation": "Mean over origins per site/seed, mean over seeds per site, equal-weight mean over sites",
        "rank_definition": "Spearman across four candidate MAEs with average tied ranks; undefined when constant or fewer than 3 feedback origins",
        "oracle_warning": "Oracle4 selects one candidate using future exact outcomes; nondeployable, and not a lower bound for mixtures",
        "signed_regret_warning": "Method MAE minus hindsight best single candidate MAE can be negative because combinations can beat every candidate",
        "disagreement_definition": "Mean across 14 future days of population standard deviation across the four candidate forecasts",
        "rise_note": "These diagnostics concern forecast MAE and ranking, not clinical outbreaks",
        "external_note": "Stanford has its own earlier validation period; it is a separate temporal evaluation, not untouched transfer",
        "uncertainty_note": "These are descriptive mechanism summaries, not independent-observation significance tests",
        "frozen_selection_sha256": digest(frozen_path), "script_sha256": digest(__file__),
        "datasets": args.datasets, "n_diagnostic_rows": len(frame),
        "pooled_by_scenario": pooled, "by_role": by_role, "by_staleness": by_age,
    }
    (output_dir / "diagnostics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    figures = output_dir / "figures"
    figures.mkdir(exist_ok=True)
    make_plot(pooled, by_age, figures / "adaptation_mechanism.png")
    print(f"Wrote {len(frame)} explanatory rows, diagnostics.json and figures/adaptation_mechanism.png", flush=True)


if __name__ == "__main__":
    main()
