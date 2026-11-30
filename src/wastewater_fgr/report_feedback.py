"""Exploratory report-set feedback; does not change frozen forecasting code.

Non-detect intervals are working reporting assumptions, not calibrated physical
bounds. This function receives historical reports, not future forecast features.
"""
from __future__ import annotations
import numpy as np


def report_feedback(origin, origins, forecasts, days, lower, upper, exact, mask,
                    lag, horizon, scale):
    """Average within each mature backtest, then across backtests as in FGR.

    Slice permitted target dates before inspecting any values or bounds. A hidden
    or unreleased report may be NaN and must have no effect on the result.
    """
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Feedback scale must be finite and positive")
    mature = (origins + horizon + lag <= origin) & (origins >= origin - 84)
    errors, seen = [], set()
    incidences = nondetect = zero = identical = 0
    for pos in np.flatnonzero(mature):
        past = origins[pos]
        valid = mask & (days > past) & (days <= past + horizon) & (days + lag <= origin)
        if not valid.any():
            continue
        lo, hi = lower[valid], upper[valid]
        if not np.isfinite(lo).all() or not np.isfinite(hi).all() or np.any(lo > hi):
            raise ValueError("Available report bounds must be finite and ordered")
        leads = days[valid] - past - 1
        pred = forecasts[pos][:, leads]
        if not np.isfinite(pred).all():
            raise ValueError("Mature historical forecasts must be finite")
        distances = np.maximum(lo - pred, 0) + np.maximum(pred - hi, 0)
        errors.append(distances.mean(axis=1) / scale)
        seen.update(days[valid].tolist())
        incidences += int(valid.sum())
        nd = ~exact[valid]
        nondetect += int(nd.sum())
        zero += int(np.all(distances[:, nd] == 0, axis=0).sum())
        identical += int((np.ptp(distances[:, nd], axis=0) <= 1e-12).sum())
    stats = (np.mean(errors, axis=0) if errors else np.zeros(forecasts.shape[1]),
             np.zeros(forecasts.shape[1]), len(errors), len(seen),
             max(seen) + lag if seen else 0)
    diagnostics = dict(target_incidences=incidences, nondetect_incidences=nondetect,
                       nondetect_zero_loss_incidences=zero,
                       nondetect_identical_loss_incidences=identical)
    return stats, diagnostics
