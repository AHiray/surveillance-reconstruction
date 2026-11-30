"""Causal, NumPy-only components for sparse wastewater forecasting.

Dates are integer days on one shared calendar; values are already transformed.
The caller owns transformation, unit harmonisation, and duplicate aggregation.
An ``observed=False`` row is permanently unavailable, even after its date passes.
No function reads a masked or not-yet-available value when calculating outputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


RECONSTRUCTIONS = ("locf", "linear", "smooth", "local_trend", "missing")


def _integer(value: int, name: str, minimum: int | None = None) -> int:
    if isinstance(value, (bool, np.bool_)) or int(value) != value:
        raise ValueError(f"{name} must be an integer")
    value = int(value)
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


def visible_observations(
    origin: int,
    days: Iterable[int],
    values: Iterable[float],
    *,
    observed: Iterable[bool] | None = None,
    reporting_lag: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return sorted observations available at ``origin``.

    A fixed reporting lag is a sensitivity assumption, not inferred reporting
    latency. Rows hidden by the persistent mask or availability cutoff are
    discarded *before* validating values. Changing their values therefore
    cannot affect the result. Visible dates must be unique; aggregate technical
    replicates in the data preparation layer with a documented rule.
    """
    origin = _integer(origin, "origin")
    lag = _integer(reporting_lag, "reporting_lag", 0)
    d = np.asarray(days)
    y = np.asarray(values)
    if d.ndim != 1 or y.ndim != 1 or len(d) != len(y):
        raise ValueError("days and values must be equal-length 1D arrays")
    if not np.issubdtype(d.dtype, np.number):
        raise ValueError("days must be integer calendar indices")
    if not np.all(np.isfinite(d)) or np.any(d != np.floor(d)):
        raise ValueError("days must be finite integer calendar indices")
    d = d.astype(np.int64)
    if observed is None:
        keep = np.ones(len(d), dtype=bool)
    else:
        keep = np.asarray(observed)
        if keep.shape != d.shape or keep.dtype != np.dtype(bool):
            raise ValueError("observed must be a boolean array matching days")
        keep = keep.copy()
    keep &= d + lag <= origin
    d = d[keep]
    y = y[keep].astype(float)
    if not np.all(np.isfinite(y)):
        raise ValueError("visible observations must have finite values")
    order = np.argsort(d, kind="stable")
    d, y = d[order], y[order]
    if len(d) > 1 and np.any(np.diff(d) == 0):
        raise ValueError("aggregate duplicate visible dates before forecasting")
    return d, y


def _recent_trend(
    days: np.ndarray, values: np.ndarray, window_days: int = 28
) -> tuple[float, float, float]:
    """Robust slope and bounded support, estimated from visible recent data."""
    recent = days >= days[-1] - window_days
    d, y = days[recent][-20:], values[recent][-20:]
    if len(d) < 3:
        return 0.0, float(y[-1]), float(y[-1])
    dx = d[None, :] - d[:, None]
    dy = y[None, :] - y[:, None]
    slope = float(np.median(dy[dx > 0] / dx[dx > 0]))
    # An amplitude-based bound prevents two close noisy samples from creating
    # arbitrarily large projections across an outage.
    spread = max(float(np.quantile(y, 0.75) - np.quantile(y, 0.25)), 1e-6)
    slope = float(np.clip(slope, -spread / 7.0, spread / 7.0))
    return slope, float(np.min(y) - 2 * spread), float(np.max(y) + 2 * spread)


def _trend_projection(
    days: np.ndarray, values: np.ndarray, targets: np.ndarray, damping_days: float
) -> np.ndarray:
    if not np.isfinite(damping_days) or damping_days <= 0:
        raise ValueError("damping_days must be positive and finite")
    slope, lower, upper = _recent_trend(days, values)
    elapsed = np.maximum(targets - days[-1], 0)
    effective_elapsed = damping_days * (-np.expm1(-elapsed / damping_days))
    return np.clip(values[-1] + slope * effective_elapsed, lower, upper)


def reconstruction(
    origin: int,
    days: Iterable[int],
    values: Iterable[float],
    kind: str,
    context_length: int = 256,
    *,
    observed: Iterable[bool] | None = None,
    reporting_lag: int = 0,
) -> np.ndarray:
    """Build a daily history of length ``context_length`` ending at ``origin``.

    Every candidate preserves supplied observed points. Leading dates before
    the first available sample remain NaN. ``linear`` interpolates between
    available endpoints, then holds the last sample; ``smooth`` smooths only
    its interior gaps with a five-day triangular kernel and restores samples.
    ``local_trend`` uses linear interior interpolation with a bounded, damped
    recent trend in the trailing gap. ``missing`` leaves all gaps as NaN.
    Interpolation may use both endpoints inside the available history; it never
    uses an endpoint unavailable at the forecast origin.
    """
    origin = _integer(origin, "origin")
    length = _integer(context_length, "context_length", 1)
    if kind not in RECONSTRUCTIONS:
        raise ValueError(f"unknown reconstruction {kind!r}; choose {RECONSTRUCTIONS}")
    d, y = visible_observations(
        origin, days, values, observed=observed, reporting_lag=reporting_lag
    )
    grid = np.arange(origin - length + 1, origin + 1, dtype=np.int64)
    out = np.full(length, np.nan)
    if not len(d):
        return out
    known = (d >= grid[0]) & (d <= origin)
    positions = d[known] - grid[0]
    if kind == "missing":
        out[positions] = y[known]
        return out
    supported = grid >= d[0]
    if kind == "locf":
        idx = np.searchsorted(d, grid[supported], side="right") - 1
        out[supported] = y[idx]
    else:
        out[supported] = np.interp(grid[supported], d, y)
        if kind == "smooth" and np.any(supported):
            interior = out[supported]
            kernel = np.array([1, 2, 3, 2, 1], dtype=float) / 9
            smoothed = np.convolve(np.pad(interior, (2, 2), mode="edge"), kernel, mode="valid")
            out[supported] = smoothed
            out[grid > d[-1]] = y[-1]
        elif kind == "local_trend":
            trailing = grid > d[-1]
            out[trailing] = _trend_projection(d, y, grid[trailing], 14.0)
    out[positions] = y[known]
    return out


def _baseline_inputs(origin, days, values, horizon, observed, reporting_lag):
    origin = _integer(origin, "origin")
    horizon = _integer(horizon, "horizon", 1)
    d, y = visible_observations(
        origin, days, values, observed=observed, reporting_lag=reporting_lag
    )
    if not len(d):
        raise ValueError("at least one visible observation is required")
    return d, y, np.arange(origin + 1, origin + horizon + 1)


def forecast_persistence(
    origin, days, values, horizon, *, observed=None, reporting_lag=0
) -> np.ndarray:
    """Forecast the last available transformed observation at every horizon."""
    _, y, targets = _baseline_inputs(origin, days, values, horizon, observed, reporting_lag)
    return np.full(len(targets), y[-1], dtype=float)


def forecast_damped_local_trend(
    origin, days, values, horizon, *, observed=None, reporting_lag=0, damping_days=14.0
) -> np.ndarray:
    """Robust trend on actual dates; extrapolation includes latest-sample age."""
    d, y, targets = _baseline_inputs(origin, days, values, horizon, observed, reporting_lag)
    return _trend_projection(d, y, targets, damping_days)


def forecast_local_level_kalman(
    origin,
    days,
    values,
    horizon,
    *,
    observed=None,
    reporting_lag=0,
    observation_variance: float | None = None,
    process_variance: float | None = None,
    q_over_r: float = 1.0 / 7.0,
) -> np.ndarray:
    """Local-level filter with process variance proportional to elapsed days.

    Noise estimates, if omitted, use only the visible prefix. These are robust
    plug-in estimates, not maximum-likelihood parameter fitting. The state has
    no drift, so its mean forecast is constant while uncertainty would grow.
    """
    d, y, targets = _baseline_inputs(origin, days, values, horizon, observed, reporting_lag)
    if observation_variance is None:
        if len(y) > 1:
            differences = np.diff(y)
            robust_sd = 1.4826 * float(np.median(np.abs(differences - np.median(differences))))
            observation_variance = max(robust_sd**2 / 2.0, 1e-4)
        else:
            observation_variance = 1e-2
    r = float(observation_variance)
    if not np.isfinite(q_over_r) or q_over_r < 0:
        raise ValueError("q_over_r must be nonnegative and finite")
    q = r * q_over_r if process_variance is None else float(process_variance)
    if not np.isfinite(r) or r <= 0 or not np.isfinite(q) or q < 0:
        raise ValueError("observation_variance must be > 0 and process_variance >= 0")
    mean, variance = float(y[0]), r
    for i in range(1, len(d)):
        variance += q * float(d[i] - d[i - 1])
        gain = variance / (variance + r)
        mean += gain * (y[i] - mean)
        variance *= 1 - gain
    return np.full(len(targets), mean, dtype=float)


def forecast_local_linear_kalman(
    origin,
    days,
    values,
    horizon,
    *,
    observed=None,
    reporting_lag=0,
    observation_variance: float | None = None,
    process_variance: float | None = None,
    q_over_r: float = 1.0 / 343.0,
) -> np.ndarray:
    """Continuous-time local linear trend with noisy observed log levels.

    State is [level, slope/day]. Across gap dt, F=[[1,dt],[0,1]] and
    Q=q*[[dt**3/3,dt**2/2],[dt**2/2,dt]], corresponding to Brownian slope.
    This is a simple statistical baseline, not a reproduction of any published
    wastewater model. ``q_over_r`` is a validation-tunable process/observation
    noise ratio; explicit process_variance overrides the ratio. Predictions
    are unconstrained on the transformed scale.
    """
    d, y, targets = _baseline_inputs(origin, days, values, horizon, observed, reporting_lag)
    if observation_variance is None:
        if len(y) > 1:
            differences = np.diff(y)
            robust_sd = 1.4826 * float(np.median(np.abs(differences - np.median(differences))))
            observation_variance = max(robust_sd**2 / 2.0, 1e-4)
        else:
            observation_variance = 1e-2
    r = float(observation_variance)
    if not np.isfinite(q_over_r) or q_over_r < 0:
        raise ValueError("q_over_r must be nonnegative and finite")
    q = r * q_over_r if process_variance is None else float(process_variance)
    if not np.isfinite(r) or r <= 0 or not np.isfinite(q) or q < 0:
        raise ValueError("observation_variance must be > 0 and process_variance >= 0")
    state = np.array([y[0], 0.0], dtype=float)
    covariance = np.diag([r, r / 49.0])
    observation = np.array([1.0, 0.0])
    for i in range(1, len(d)):
        dt = float(d[i] - d[i - 1])
        transition = np.array([[1.0, dt], [0.0, 1.0]])
        process_noise = q * np.array([[dt**3 / 3.0, dt**2 / 2.0], [dt**2 / 2.0, dt]])
        state = transition @ state
        covariance = transition @ covariance @ transition.T + process_noise
        gain = covariance[:, 0] / (covariance[0, 0] + r)
        state += gain * (y[i] - state[0])
        # Joseph form protects covariance symmetry/positivity during long gaps.
        update = np.eye(2) - np.outer(gain, observation)
        covariance = update @ covariance @ update.T + r * np.outer(gain, gain)
    return state[0] + (targets - d[-1]) * state[1]


@dataclass(frozen=True)
class BacktestForecast:
    """Cached forecasts made at origin; predictions have shape (candidates, days)."""

    origin: int
    predictions: np.ndarray


@dataclass(frozen=True)
class FeedbackResult:
    weights: np.ndarray
    losses: np.ndarray
    n_backtests: int
    n_targets: int
    fallback: bool


def feedback_weights(
    origin: int,
    backtests: Iterable[BacktestForecast],
    days: Iterable[int],
    values: Iterable[float],
    *,
    observed: Iterable[bool] | None = None,
    reporting_lag: int = 0,
    eta: float = 4.0,
    window_days: int = 56,
    min_backtests: int = 3,
    loss_scale: float = 1.0,
    max_backtests: int | None = 8,
    n_candidates: int | None = None,
) -> FeedbackResult:
    """Compute FGR weights from fully mature, permanently visible feedback.

    All records in a call must have a common horizon and candidate count.
    The forecast at u covers calendar days u+1,...,u+H. It is eligible only
    when u+H+reporting_lag <= origin. Each eligible origin contributes one MAE
    per candidate, averaged over its available retained targets; origins then
    receive equal weight. ``n_targets`` counts origin-target instances, so an
    observed value can count twice when forecast horizons overlap.

    The caller must cache each forecast from the history available at its own
    origin. This function can enforce feedback visibility but cannot audit the
    provenance of a supplied forecast. Candidate losses are MAE only (lambda=0).
    ``loss_scale`` must be fixed using pre-test data or remain 1.0.
    """
    origin = _integer(origin, "origin")
    lag = _integer(reporting_lag, "reporting_lag", 0)
    window = _integer(window_days, "window_days", 1)
    minimum = _integer(min_backtests, "min_backtests", 1)
    maximum = None if max_backtests is None else _integer(max_backtests, "max_backtests", 1)
    if not np.isfinite(eta) or eta < 0:
        raise ValueError("eta must be nonnegative and finite")
    if not np.isfinite(loss_scale) or loss_scale <= 0:
        raise ValueError("loss_scale must be positive and finite")
    records = list(backtests)
    expected_shape = None
    parsed = []
    seen_origins = set()
    for record in records:
        u = _integer(record.origin, "backtest origin")
        predictions = np.asarray(record.predictions, dtype=float)
        if predictions.ndim != 2 or min(predictions.shape) < 1:
            raise ValueError("backtest predictions must have shape (candidates, horizon)")
        if expected_shape is None:
            expected_shape = predictions.shape
        elif predictions.shape != expected_shape:
            raise ValueError("all backtests must use a common candidate count and horizon")
        if u in seen_origins:
            raise ValueError("backtest origins must be unique")
        seen_origins.add(u)
        if origin - window <= u and u + predictions.shape[1] + lag <= origin:
            parsed.append((u, predictions))
    inferred_k = expected_shape[0] if expected_shape else 4
    k = inferred_k if n_candidates is None else _integer(n_candidates, "n_candidates", 1)
    if expected_shape and k != inferred_k:
        raise ValueError("n_candidates disagrees with backtest predictions")
    d, y = visible_observations(origin, days, values, observed=observed, reporting_lag=lag)
    scored = []
    for u, predictions in sorted(parsed, key=lambda item: item[0], reverse=True):
        target_mask = (d > u) & (d <= u + predictions.shape[1])
        if not np.any(target_mask):
            continue
        target_days, target_y = d[target_mask], y[target_mask]
        pred_y = predictions[:, target_days - u - 1]
        if not np.all(np.isfinite(pred_y)):
            raise ValueError("scored candidate predictions must all be finite")
        scored.append((np.mean(np.abs(pred_y - target_y[None, :]), axis=1), len(target_y)))
        if maximum is not None and len(scored) >= maximum:
            break
    losses = np.mean([row[0] for row in scored], axis=0) if scored else np.full(k, np.nan)
    fallback = len(scored) < minimum
    if fallback:
        weights = np.full(k, 1.0 / k)
    else:
        logits = -eta * ((losses - np.min(losses)) / loss_scale)
        weights = np.exp(logits)
        weights /= weights.sum()
    return FeedbackResult(weights, losses, len(scored), sum(row[1] for row in scored), fallback)
