"""Small exploratory alternatives with explicit report-availability boundaries.

Values and forecasts are on the caller's transformed scale. These functions
neither infer censoring thresholds nor inspect hidden measurement values.
"""

from __future__ import annotations

import numpy as np

from .core import _baseline_inputs, _integer, visible_observations


def feedback_by_date(
    origin, origins, forecasts, days, values, exact, mask, lag, horizon, scale,
    window_days=84,
):
    """Return origin-weighted and unique-target-date-weighted mature feedback.

    A historical origin ``u`` must be in the trailing origin window and its
    entire requested horizon must have been released: ``u+horizon+lag <= origin``.
    Only retained, exact, released measurements can be targets. Multiple errors
    for one target date are averaged *within that date* before dates receive
    equal weight. Absolute losses are divided by ``scale``; signed residuals
    (truth minus prediction) remain in transformed-value units.

    Forecast arrays have shape (origins, experts, cached_horizon), where the
    cached horizon may exceed the requested horizon. Only scored entries need
    be finite. ``n_backtests`` counts origins with at least one usable target;
    ``latest`` is the latest scored collection date, or None when empty, and
    ``age`` is its calendar age at issuance (not time since release).
    """
    origin = _integer(origin, "origin")
    lag = _integer(lag, "lag", 0)
    horizon = _integer(horizon, "horizon", 1)
    window_days = _integer(window_days, "window_days", 1)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be positive and finite")
    u = np.asarray(origins)
    p = np.asarray(forecasts)
    if u.ndim != 1 or not np.issubdtype(u.dtype, np.number):
        raise ValueError("origins must be a 1D integer calendar array")
    if not np.all(np.isfinite(u)) or np.any(u != np.floor(u)):
        raise ValueError("origins must be finite integer calendar indices")
    u = u.astype(np.int64)
    if len(np.unique(u)) != len(u):
        raise ValueError("backtest origins must be unique")
    if p.ndim != 3 or p.shape[0] != len(u) or p.shape[1] < 1 or p.shape[2] < horizon:
        raise ValueError("forecasts must have shape (origins, experts, cached_horizon >= horizon)")
    d = np.asarray(days)
    exact = np.asarray(exact)
    mask = np.asarray(mask)
    if exact.shape != d.shape or exact.dtype != np.dtype(bool):
        raise ValueError("exact must be a boolean array matching days")
    if mask.shape != d.shape or mask.dtype != np.dtype(bool):
        raise ValueError("mask must be a boolean array matching days")
    d, y = visible_observations(
        origin, days, values, observed=exact & mask, reporting_lag=lag
    )
    k = p.shape[1]
    origin_losses = []
    date_errors = {}
    eligible = (u >= origin - window_days) & (u + horizon + lag <= origin)
    for row in np.flatnonzero(eligible):
        selected = (d > u[row]) & (d <= u[row] + horizon)
        if not np.any(selected):
            continue
        target_days, truth = d[selected], y[selected]
        predicted = p[row][:, target_days - u[row] - 1].astype(float)
        if not np.all(np.isfinite(predicted)):
            raise ValueError("scored candidate predictions must all be finite")
        errors = truth[None, :] - predicted
        origin_losses.append(np.mean(np.abs(errors), axis=1) / scale)
        for date, error in zip(target_days, errors.T):
            date_errors.setdefault(int(date), []).append(error)
    if not origin_losses:
        return {
            "loss_origin": np.zeros(k), "loss_date": np.zeros(k),
            "residual_date": np.zeros(k), "n_backtests": 0,
            "n_unique": 0, "latest": None, "age": float("inf"),
        }
    date_abs = [np.mean(np.abs(errors), axis=0) for errors in date_errors.values()]
    date_signed = [np.mean(errors, axis=0) for errors in date_errors.values()]
    latest = max(date_errors)
    return {
        "loss_origin": np.mean(origin_losses, axis=0),
        "loss_date": np.mean(date_abs, axis=0) / scale,
        "residual_date": np.mean(date_signed, axis=0),
        "n_backtests": len(origin_losses), "n_unique": len(date_errors),
        "latest": latest, "age": float(origin - latest),
    }


def blend_weights(loss, eta, n_backtests, prior=None, n_unique=0, age=float("inf"), tau=0):
    """Softmax loss weights, optionally shrunk toward a fixed prior.

    Fewer than three scored backtest origins always returns the prior. With
    ``tau>0``, the adaptive share is n_unique/(n_unique+tau)*exp(-age/28).
    A missing prior is uniform. ``tau=0`` disables support shrinkage.
    """
    loss = np.asarray(loss, dtype=float)
    if loss.ndim != 1 or len(loss) < 1:
        raise ValueError("loss must be a nonempty 1D array")
    n_backtests = _integer(n_backtests, "n_backtests", 0)
    n_unique = _integer(n_unique, "n_unique", 0)
    if not np.isfinite(eta) or eta < 0:
        raise ValueError("eta must be nonnegative and finite")
    if not np.isfinite(tau) or tau < 0:
        raise ValueError("tau must be nonnegative and finite")
    if np.isnan(age) or age < 0:
        raise ValueError("age must be nonnegative or positive infinity")
    if prior is None:
        base = np.full(len(loss), 1.0 / len(loss))
    else:
        base = np.asarray(prior, dtype=float)
        if (base.shape != loss.shape or not np.all(np.isfinite(base))
                or np.any(base < 0) or not np.any(base > 0)):
            raise ValueError("prior must match loss and contain finite nonnegative weights with positive sum")
        base = base / np.max(base)
        base = base / base.sum()
    if n_backtests < 3:
        return base.copy()
    if not np.all(np.isfinite(loss)):
        raise ValueError("losses used for adaptation must be finite")
    if eta == 0:
        adaptive = np.full(len(loss), 1.0 / len(loss))
    else:
        with np.errstate(over="ignore", under="ignore"):
            adaptive = np.exp(-eta * (loss - np.min(loss)))
        adaptive /= adaptive.sum()
    if tau > 0:
        share = n_unique / (n_unique + tau) * np.exp(-age / 28.0)
        adaptive = share * adaptive + (1 - share) * base
    return adaptive / adaptive.sum()


def robust_level_forecast(
    origin, days, values, horizon, observed=None, reporting_lag=0, window_days=14,
):
    """Hold the median of available collections in the last calendar window.

    The window is ``origin-window_days < collection_day <= origin``; if no
    available sample falls in it, hold the latest available sample instead.
    """
    window_days = _integer(window_days, "window_days", 1)
    d, y, targets = _baseline_inputs(origin, days, values, horizon, observed, reporting_lag)
    recent = d > origin - window_days
    level = float(np.median(y[recent])) if np.any(recent) else float(y[-1])
    return np.full(len(targets), level, dtype=float)


def robust_trend_forecast(
    origin, days, values, horizon, observed=None, reporting_lag=0,
    q_over_r=0.001, clip=2,
):
    """Irregular local-linear filter with a clipped standardized innovation.

    Uses the same visible-prefix MAD noise estimate, continuous-time transition
    and Joseph covariance update as the core local-linear baseline. Clipping
    limits the mean update; covariance remains the Gaussian approximation, so
    this is not an exact robust posterior or an uncertainty-coverage guarantee.
    ``clip=inf`` recovers the core local-linear mean with the same q_over_r.
    Forecast elapsed time includes the age of the last available collection.
    """
    d, y, targets = _baseline_inputs(origin, days, values, horizon, observed, reporting_lag)
    if not np.isfinite(q_over_r) or q_over_r < 0:
        raise ValueError("q_over_r must be nonnegative and finite")
    if np.isnan(clip) or clip <= 0:
        raise ValueError("clip must be positive or positive infinity")
    if len(y) > 1:
        differences = np.diff(y)
        robust_sd = 1.4826 * float(np.median(np.abs(differences - np.median(differences))))
        r = max(robust_sd**2 / 2.0, 1e-4)
    else:
        r = 1e-2
    q = r * q_over_r
    state = np.array([y[0], 0.0], dtype=float)
    covariance = np.diag([r, r / 49.0])
    observation = np.array([1.0, 0.0])
    for i in range(1, len(d)):
        dt = float(d[i] - d[i - 1])
        transition = np.array([[1.0, dt], [0.0, 1.0]])
        process_noise = q * np.array([[dt**3 / 3.0, dt**2 / 2.0], [dt**2 / 2.0, dt]])
        state = transition @ state
        covariance = transition @ covariance @ transition.T + process_noise
        innovation_variance = covariance[0, 0] + r
        gain = covariance[:, 0] / innovation_variance
        bound = clip * np.sqrt(innovation_variance)
        innovation = np.clip(y[i] - state[0], -bound, bound)
        state += gain * innovation
        update = np.eye(2) - np.outer(gain, observation)
        covariance = update @ covariance @ update.T + r * np.outer(gain, gain)
    return state[0] + (targets - d[-1]) * state[1]
