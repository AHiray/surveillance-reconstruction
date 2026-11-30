"""Score the locked new-site confirmation without fitting any parameters."""
from pathlib import Path
import json
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_ideation as experiment
from run_ideation_confirmation import load_confirmation_banks


def main():
    out = experiment.OUT / "confirmation"
    if (out / "selected_origins.csv.gz").exists():
        raise FileExistsError("Preserving existing confirmation scores")
    lock_path = experiment.OUT / "method_lock.json"
    selection_path = experiment.OUT / "refit" / "selection.json"
    lock = json.loads(lock_path.read_text())
    for key, path in (("driver", ROOT / "scripts" / "run_ideation.py"),
                      ("methods", ROOT / "src" / "wastewater_fgr" / "ideation.py"),
                      ("config", experiment.CONFIG_PATH)):
        if experiment.fc.digest(path) != lock["inputs"][key]:
            raise ValueError(f"Locked prediction specification changed: {key}")
    selected = json.loads(selection_path.read_text())
    lock_hash = experiment.fc.digest(lock_path)
    selection_hash = experiment.fc.digest(selection_path)
    runs = load_confirmation_banks(lock_path, lock_hash, selection_path, selection_hash, allow_empty=True)
    experiment.event("confirmation_scoring_started", method_lock_sha256=lock_hash,
                     refit_selection_sha256=selection_hash)
    # Keep the full fixed cohort even when cleaning, visibility or target
    # support makes a site/condition impossible to score. No replacement.
    forecast_manifest = json.loads((out / "forecast_manifest.json").read_text())
    support = {}
    for entry in forecast_manifest["runs"]:
        meta = entry["meta"]
        key = (meta["stream_id"], meta["scenario"], meta["seed"], meta["lag"])
        support[key] = dict(**meta, raw_forecast_status=entry["status"],
                            test_origins=0, scored_origins=0, trend_origins=0,
                            scored_methods=0, scored_method_rows=0,
                            reason=entry.get("reason", "no_test_origins"))
    tables, records = [], []
    for run in runs:
        # Pretest histories supply causal feedback, but no new-site validation
        # scores are inspected or used to choose model or threshold settings.
        indices = run["origins"] >= run["test_start"]
        scoped = dict(run)
        for key in ("origins", "predictions", "feedback_loss_origin", "feedback_loss_date",
                    "feedback_residual_date", "n_backtests", "n_unique", "feedback_age",
                    "sample_age", "n_recent28", "censored_fraction28"):
            if key in scoped:
                scoped[key] = run[key][indices]
        key = f"cdc|{run['meta']['scenario']}"
        meta = run["meta"]
        support_row = support[(meta["stream_id"], meta["scenario"], meta["seed"], meta["lag"])]
        support_row["test_origins"] = int(indices.sum())
        if not indices.any():
            continue
        scored_origins, trend_origins = set(), set()
        for method in lock["confirmation_methods"]:
            setting = selected[key][method]
            forecast = experiment.predict(scoped, method, setting["parameters"])
            frame = experiment.score_run(scoped, forecast, "confirmation")
            if frame.empty:
                continue
            assert set(frame.split) == {"test"}
            frame["method"] = method
            frame["cohort"] = "confirmation"
            tables.append(frame)
            scored_origins.update(frame.origin)
            trend_origins.update(frame.loc[frame.trend_valid, "origin"])
            support_row["scored_methods"] += 1
            support_row["scored_method_rows"] += len(frame)
        support_row.update(scored_origins=len(scored_origins), trend_origins=len(trend_origins),
                           reason="" if scored_origins else "no_exact_test_targets")
    full = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(columns=[
        "dataset", "stream_id", "scenario", "seed", "lag", "role", "origin", "split",
        "method", "cohort", "mae", "trend_valid", "actual_rise", "risk_ratio"])
    for (dataset, scenario, method), frame in full.groupby(["dataset", "scenario", "method"]):
        calibration = selected[f"{dataset}|{scenario}"][method]["calibration"]
        records.extend(dict(dataset=dataset, scenario=scenario, method=method, **row)
                       for row in experiment.summarize(frame, calibration))
    full.to_csv(out / "selected_origins.csv.gz", index=False)
    summary = pd.DataFrame(records) if records else pd.DataFrame(columns=[
        "dataset", "scenario", "method", "split", "cohort", "mae", "sites", "origins"])
    summary.to_csv(out / "summary.csv", index=False)
    pd.DataFrame(list(support.values())).to_csv(out / "support.csv", index=False)
    experiment.write_json(out / "selection.json", {key: value for key, value in selected.items()
                                                  if key.startswith("cdc|")})
    experiment.write_json(out / "manifest.json", dict(
        status="complete" if len(full) else "no_eligible_data",
        completed=experiment.datetime.now(experiment.timezone.utc).isoformat(),
        method_lock_sha256=lock_hash, refit_selection_sha256=selection_hash,
        scorer_sha256=experiment.fc.digest(Path(__file__)),
        predictor_sha256=experiment.fc.digest(ROOT / "scripts" / "run_ideation.py"),
        run_count=len(runs), scored_rows=len(full), sites=int(full.stream_id.nunique()),
        fixed_sites=len(lock["confirmation"]["cohort_ids"]), fixed_conditions=len(support),
        note="Fresh-to-project same-network new-site retrospective confirmation; no global retuning.",
        files={name: experiment.fc.digest(out / name) for name in
               ["selected_origins.csv.gz", "summary.csv", "support.csv", "selection.json"]}))
    experiment.event("confirmation_scoring_completed", manifest_sha256=experiment.fc.digest(out / "manifest.json"))
    if len(full):
        print(f"Scored {len(full)} rows across {full.stream_id.nunique()} sites", flush=True)
    else:
        print(f"No eligible confirmation test outcomes; retained {len(support)} fixed conditions without replacement", flush=True)


if __name__ == "__main__":
    main()
