"""Flow-informed past reconstruction on the original concentration scale."""
from __future__ import annotations

import numpy as np

from .core import _integer, reconstruction, visible_observations


def flow_reconstruction(
    origin, days, values, flows, observed=None, reporting_lag=0,
    context_length=256,
):
    """Reconstruct log10(1 + concentration), using paired past flow only.

    Within the context, linearly interpolate reference-flow concentrations
    C*Q/Q_ref, on their log1p scale; convert the daily history back using
    carry-forward flow. Q_ref is the median retained positive flow. This is
    a load-inspired interpolation assumption, not an infection estimate.

    Both concentration and flow on masked or unreleased rows remain hidden.
    Flow must be finite and positive at every retained context sample;
    otherwise the entire origin falls back to ordinary linear interpolation.
    Values before the first retained context sample remain missing. The
    result is a PAST concentration context: no future flow forecast is used.
    """
    origin = _integer(origin, "origin")
    length = _integer(context_length, "context_length", 1)
    d, y, q = np.asarray(days), np.asarray(values), np.asarray(flows)
    if any(a.ndim != 1 for a in (d, y, q)) or not (len(d) == len(y) == len(q)):
        raise ValueError("days, values and flows must be equal-length 1D arrays")

    # Select row identities first; never convert unavailable measurements.
    vd, row_ids = visible_observations(
        origin, d, np.arange(len(d), dtype=float),
        observed=observed, reporting_lag=reporting_lag,
    )
    context = vd >= origin - length + 1
    vd, row_ids = vd[context], row_ids[context].astype(int)
    vy = y[row_ids].astype(float)
    ordinary = reconstruction(origin, vd, vy, "linear", length)
    if not len(vd):
        return ordinary
    if np.any(vy < 0):
        raise ValueError("flow reconstruction requires log10(1 + nonnegative C)")
    try:
        vq = q[row_ids].astype(float)
    except (TypeError, ValueError):
        return ordinary
    if not np.all(np.isfinite(vq) & (vq > 0)):
        return ordinary
    # The constant-flow identity also avoids unnecessary round-off.
    if np.all(vq == vq[0]):
        return ordinary

    ln10 = np.log(10.0)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        q_ref = float(np.median(vq))
        z = np.log1p(np.expm1(ln10 * vy) * (vq / q_ref)) / ln10
    if not np.all(np.isfinite(z)) or not np.isfinite(q_ref) or q_ref <= 0:
        return ordinary
    z_grid = reconstruction(origin, vd, z, "linear", length)
    grid = np.arange(origin - length + 1, origin + 1)
    supported = grid >= vd[0]
    q_grid = vq[np.searchsorted(vd, grid[supported], side="right") - 1]
    out = np.full(length, np.nan)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        out[supported] = np.log1p(
            np.expm1(ln10 * z_grid[supported]) * (q_ref / q_grid)
        ) / ln10
    if not np.all(np.isfinite(out[supported])):
        return ordinary
    out[vd - grid[0]] = vy
    return out
