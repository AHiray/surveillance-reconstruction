"""Generate and cache forecasts without exposing evaluator-only outcomes."""
from __future__ import annotations
import hashlib
import json
import os
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from . import core

ROOT = Path(__file__).resolve().parents[2]
KINDS = list(core.RECONSTRUCTIONS)
BASE_NAMES = ["persistence", "local_trend", "level_0.01", "level_0.1", "level_1",
              "trend_0.0001", "trend_0.001", "trend_0.01"]


def day(s):
    return date.fromisoformat(str(s)[:10]).toordinal()


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def observation_mask(days, scenario, seed, stream_id):
    """A value-blind, permanently fixed observation intervention.

    Weekly retains the first available measurement in each shifted calendar
    week. Outage removes 21 consecutive calendar days every 84 days, with
    deterministic stream/seed-specific phase. No outcome enters either mask.
    """
    days = np.asarray(days, dtype=int)
    if scenario == "native":
        return np.ones(len(days), dtype=bool)
    if scenario == "weekly":
        bins = (days - 2 * seed) // 7
        return np.r_[True, bins[1:] != bins[:-1]]
    if scenario == "outage":
        key = hashlib.sha256(f"{stream_id}:{seed}:8803".encode()).digest()
        phase = int.from_bytes(key[:4], "little") % 84
        return (days - phase) % 84 >= 21
    raise ValueError(scenario)


def load_dataset(dataset):
    frame = pd.read_csv(ROOT / "data" / "processed" / f"{dataset}_observations.csv")
    frame["day"] = frame.date.map(day)
    frame["label_exact"] = frame.label_exact.astype(bool)
    frame["y"] = frame.y.astype(float)
    return frame.sort_values(["stream_id", "day"])


def dataset_dates(dataset):
    if dataset == "cdc":
        return day("2024-01-01"), day("2025-01-01"), day("2026-10-27")
    return day("2021-11-15"), day("2022-05-15"), day("2022-09-15")


def site_roles(frame):
    ids = sorted(frame.stream_id.unique(), key=lambda s: hashlib.sha256(s.encode()).hexdigest())
    if len(ids) == 1:
        return {ids[0]: "external"}
    transfer = set(ids[:len(ids) // 3])
    return {s: "transfer" if s in transfer else "development" for s in ids}


class ChronosForecaster:
    def __init__(self, batch_size=128):
        os.environ["HF_HOME"] = str(ROOT / ".cache" / "huggingface")
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        import torch
        from chronos import BaseChronosPipeline
        self.torch = torch
        torch.set_num_threads(4)
        torch.manual_seed(8803)
        self.pipeline = BaseChronosPipeline.from_pretrained(
            str(ROOT / "models" / "chronos-bolt-small"), device_map="cpu",
            torch_dtype=torch.float32, local_files_only=True)
        self.batch_size = batch_size

    def predict(self, contexts):
        forecasts = []
        with self.torch.inference_mode():
            for start in range(0, len(contexts), self.batch_size):
                x = self.torch.as_tensor(contexts[start:start + self.batch_size], dtype=self.torch.float32)
                q = self.pipeline.predict(x, prediction_length=14).cpu().numpy()
                # Pinned model quantile grid is .1,.2,...,.9. Median index 4.
                if q.shape[1:] != (9, 14):
                    raise ValueError(f"Unexpected forecast shape {q.shape}")
                forecasts.append(q[:, 4, :])
        return np.concatenate(forecasts)


def generate(dataset="cdc", lag=0, site_limit=None, scenarios=None, seed_limit=3):
    frame = load_dataset(dataset)
    validation_start, _, dataset_end = dataset_dates(dataset)
    data_path = ROOT / "data" / "processed" / f"{dataset}_observations.csv"
    cache_dir = ROOT / "results" / "cache" / dataset
    cache_dir.mkdir(parents=True, exist_ok=True)
    signature = {"data_sha256": digest(data_path), "core_sha256": digest(core.__file__),
                 "generator_sha256": digest(__file__), "context": 256, "horizon": 14,
                 "model_revision": "772f3d25d38aec6d914c8949dab4462e2d46f5d8"}
    forecaster = None
    timings = []
    groups = list(frame.groupby("stream_id", sort=True))
    if site_limit:
        groups = groups[:site_limit]
    for stream, group in groups:
        d, y = group.day.to_numpy(int), group.y.to_numpy(float)
        start = validation_start - 84
        end = min(dataset_end, d[-1]) - 14
        if end < validation_start:
            continue
        for scenario in scenarios or ["native", "weekly", "outage"]:
            seeds = [0] if scenario == "native" else list(range(seed_limit))
            for seed in seeds:
                stem = f"{stream}_{scenario}_{seed}_lag{lag}"
                path = cache_dir / (stem + ".npz")
                meta_path = path.with_suffix(".json")
                metadata = dict(signature, dataset=dataset, stream_id=stream, scenario=scenario, seed=seed, lag=lag)
                if path.exists() and meta_path.exists():
                    saved = json.loads(meta_path.read_text())
                    if all(saved.get(k) == v for k, v in metadata.items()):
                        continue
                mask = observation_mask(d, scenario, seed, stream)
                contexts, baselines, origins, ages = [], [], [], []
                begin = time.perf_counter()
                for origin in range(start, end + 1, 7):
                    visible = mask & (d + lag <= origin) & (d >= origin - 255)
                    if visible.sum() < 3:
                        continue
                    age = origin - d[visible][-1]
                    if age > 42:
                        continue
                    vd, vy = d[visible], y[visible]
                    contexts.extend([core.reconstruction(origin, vd, vy, kind) for kind in KINDS])
                    fs = [core.forecast_persistence(origin, vd, vy, 14),
                          core.forecast_damped_local_trend(origin, vd, vy, 14)]
                    fs += [core.forecast_local_level_kalman(origin, vd, vy, 14, q_over_r=q)
                           for q in [0.01, 0.1, 1.0]]
                    fs += [core.forecast_local_linear_kalman(origin, vd, vy, 14, q_over_r=q)
                           for q in [0.0001, 0.001, 0.01]]
                    baselines.append(fs)
                    origins.append(origin)
                    ages.append(age)
                if not origins:
                    continue
                preprocessing_seconds = time.perf_counter() - begin
                if forecaster is None:
                    forecaster = ChronosForecaster()
                infer_start = time.perf_counter()
                forecasts = forecaster.predict(np.asarray(contexts)).reshape(-1, len(KINDS), 14)
                inference_seconds = time.perf_counter() - infer_start
                baselines = np.asarray(baselines)
                # Concentrations cannot be negative; the Stanford log ratio can.
                if dataset == "cdc":
                    forecasts = np.maximum(forecasts, 0)
                    baselines = np.maximum(baselines, 0)
                if not np.isfinite(forecasts).all() or not np.isfinite(baselines).all():
                    raise ValueError("Nonfinite forecast, cannot silently drop a method.")
                np.savez_compressed(path, origins=origins, forecasts=forecasts.astype("float32"),
                                    baselines=baselines.astype("float32"), mask=mask, staleness=ages)
                metadata.update(origins=len(origins), contexts=len(contexts),
                                preprocessing_seconds=preprocessing_seconds, inference_seconds=inference_seconds,
                                baseline_names=BASE_NAMES, candidates=KINDS)
                meta_path.write_text(json.dumps(metadata, indent=2) + "\n")
                timings.append(metadata)
                print(f"{dataset} {stem}: {len(origins)} origins, model {inference_seconds:.1f}s", flush=True)
    return timings
