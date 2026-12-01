"""Features on retained reports; post-hoc history descriptors kept separate."""

import numpy as np

MISSING = ["missing_rate", "max_gap", "avg_gap", "gap_position", "age", "interval_cv"]
SIGNAL = [
    "level",
    "volatility",
    "recent_slope",
    "trend_strength",
    "trend_change",
    "roughness",
    "growth",
    "autocorrelation",
]
INTER = ["age_trend", "gap_volatility"]


def transformed(y, domain):
    return np.log1p(y) if domain == "tycho" else y


def features(x, domain):
    p = np.flatnonzero(np.isfinite(x))
    v = transformed(x[p], domain)
    intervals = np.diff(p)
    ends = np.r_[-1, p, len(x)]
    gaps = np.diff(ends) - 1
    largest = np.argmax(gaps)
    slopes = np.diff(v) / intervals
    slope = slopes[-3:].mean() if len(slopes) else 0.0
    preceding = slopes[-6:-3]
    vol = np.std(v)
    corr = 0.0
    if len(v) >= 4 and min(np.std(v[:-1]), np.std(v[1:])) > 1e-8:
        corr = np.corrcoef(v[:-1], v[1:])[0, 1]
    age = len(x) - 1 - p[-1]
    values = [
        1 - len(p) / len(x),
        gaps.max(),
        np.mean(gaps[gaps > 0]) if gaps.any() else 0.0,
        (ends[largest] + (gaps[largest] + 1) / 2) / (len(x) - 1) if gaps.any() else 0.0,
        age,
        intervals.std() / intervals.mean() if len(intervals) else 0.0,
        v.mean(),
        vol,
        slope,
        abs(slope),
        slope - preceding.mean() if len(preceding) else 0.0,
        np.abs(np.diff(slopes)).mean() if len(slopes) > 1 else 0.0,
        slopes[-1] if len(slopes) else 0.0,
        corr,
        age / len(x) * slope,
        gaps.max() / len(x) * vol,
    ]
    return dict(zip(MISSING + SIGNAL + INTER, values))


def dynamics(x, domain):
    p = np.flatnonzero(np.isfinite(x))
    v = transformed(x[p], domain)
    rate = np.abs(np.diff(v)) / np.diff(p)
    return p, np.r_[rate[0], rate]
