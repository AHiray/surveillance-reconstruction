"""Isolated context-length sensitivity components; original caches stay read-only.

``build_run(source_run, context_days, forecaster)`` returns ``(run, support)``.
The returned run has the same component/feedback schema as ``ideation_bank``.
Support records cover every original cached origin, including ones that cannot
be forecast with the requested history. No evaluator outcomes enter eligibility.
"""
from __future__ import annotations

import numpy as np

import ideation_bank as bank
from wastewater_fgr import core, forecasting as fc, ideation


def build_run(source_run, context_days, forecaster=None):
    """Recompute components using a bounded daily history and causal feedback.

    The horizon stays 14 days, the mature-feedback window stays 84 days, and
    scales, sampling masks and scheduled origins stay those of the source run.
    Three available samples and a latest-sample age of at most 42 days are
    required. For 256 days, frozen neural/statistical cache values are reused;
    shorter histories require an object exposing ``predict(contexts)``.

    All statistical components receive the same bounded observations as the
    neural reconstructions. Recent-support diagnostics retain their original
    28-day definition. Feedback uses only eligible historical forecasts and
    permanently retained, exact, released reports with complete horizons.
    """
    length = core._integer(context_days, "context_days", 1)
    if length > 256:
        raise ValueError("The original origin calendar supports histories <=256 days")
    horizon = 14
    meta, raw = source_run["meta"], source_run["cache"]
    days, values, mask, exact = (
        source_run[key] for key in ("days", "values", "mask", "exact")
    )
    lag = meta["lag"]
    original_origins = np.asarray(raw["origins"], dtype=np.int64)
    support, keep, observations = [], [], []
    for i, origin in enumerate(original_origins):
        visible = mask & (days + lag <= origin) & (days >= origin - length + 1)
        count = int(visible.sum())
        age = int(origin - days[visible][-1]) if count else None
        eligible = count >= 3 and age <= 42
        support.append(dict(origin=int(origin), context_days=length,
                            n_visible=count, sample_age=age, eligible=eligible))
        if eligible:
            keep.append(i)
            observations.append((days[visible], values[visible]))
    keep = np.asarray(keep, dtype=int)
    origins = original_origins[keep].copy()
    n, k = len(origins), len(bank.NAMES)
    predictions = np.empty((n, k, horizon), dtype=np.float64)
    arrays = dict(origins=origins, predictions=predictions)
    arrays.update({key: np.empty((n, k), dtype=np.float64) for key in
                   ("feedback_loss_origin", "feedback_loss_date", "feedback_residual_date")})
    arrays.update({key: np.empty(n, dtype=np.int64) for key in
                   ("n_backtests", "n_unique", "n_recent28")})
    arrays.update({key: np.empty(n, dtype=np.float64) for key in
                   ("feedback_age", "sample_age", "censored_fraction28")})
    if length == 256:
        predictions[:, :5] = raw["forecasts"][keep, :5, :horizon]
        baseline_indices = ([1, 2, 3] if meta["dataset"] == "swiss" else
                            [fc.BASE_NAMES.index(f"level_{q}") for q in ("0.01", "0.1", "1")])
        predictions[:, 5:8] = raw["baselines"][keep][:, baseline_indices, :horizon]
        predictions[:, 8] = raw["baselines"][keep, 0, :horizon]
    elif n:
        if forecaster is None:
            raise ValueError("Shorter histories require a local forecaster")
        contexts = np.asarray([
            core.reconstruction(int(origin), vd, vy, kind, context_length=length)
            for origin, (vd, vy) in zip(origins, observations) for kind in fc.KINDS
        ])
        neural = np.asarray(forecaster.predict(contexts), dtype=np.float32)
        if neural.shape != (n * 5, horizon):
            raise ValueError(f"Unexpected neural forecast shape: {neural.shape}")
        predictions[:, :5] = neural.reshape(n, 5, horizon)
    for i, (origin, (vd, vy)) in enumerate(zip(origins, observations)):
        origin = int(origin)
        if length != 256:
            # Match the original raw-cache precision for these components.
            for j, q in enumerate((0.01, 0.1, 1.0), start=5):
                predictions[i, j] = core.forecast_local_level_kalman(
                    origin, vd, vy, horizon, q_over_r=q).astype(np.float32)
            predictions[i, 8] = core.forecast_persistence(
                origin, vd, vy, horizon).astype(np.float32)
        for j, window in enumerate((7, 14, 28), start=9):
            predictions[i, j] = ideation.robust_level_forecast(
                origin, vd, vy, horizon, window_days=window)
        predictions[i, 12] = core.forecast_damped_local_trend(origin, vd, vy, horizon)
        for j, clip in ((13, float("inf")), (14, 2)):
            predictions[i, j] = ideation.robust_trend_forecast(
                origin, vd, vy, horizon, q_over_r=0.001, clip=clip)
        if meta["dataset"] in ("cdc", "swiss"):
            np.maximum(predictions[i], 0, out=predictions[i])
        available = mask & (days + lag <= origin)
        recent = available & (days > origin - 28)
        arrays["sample_age"][i] = origin - days[available][-1]
        arrays["n_recent28"][i] = recent.sum()
        arrays["censored_fraction28"][i] = float(np.mean(~exact[recent])) if recent.any() else np.nan
    if not np.isfinite(predictions).all():
        raise ValueError("Nonfinite context-sensitivity predictions")
    for i, origin in enumerate(origins):
        feedback = ideation.feedback_by_date(
            int(origin), origins, predictions, days, values, exact, mask, lag,
            horizon, source_run["scale"], window_days=84)
        for destination, source in (("feedback_loss_origin", "loss_origin"),
                                    ("feedback_loss_date", "loss_date"),
                                    ("feedback_residual_date", "residual_date"),
                                    ("n_backtests", "n_backtests"),
                                    ("n_unique", "n_unique"), ("feedback_age", "age")):
            arrays[destination][i] = feedback[source]
    bank._validate_arrays(arrays, origins, horizon)
    run = {key: value for key, value in source_run.items() if key != "cache"}
    run.update(arrays, names=list(bank.NAMES), horizon=horizon, context_days=length)
    return run, support
