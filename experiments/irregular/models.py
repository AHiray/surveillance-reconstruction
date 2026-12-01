"""Separate shared-parameter fits and batched frozen forecasts."""

from collections import defaultdict
from copy import deepcopy
import time

import numpy as np
import torch
from torch import nn

from protocol import CONFIG
from wastewater_fgr.core import BacktestForecast, feedback_weights, reconstruction
from wastewater_fgr.forecasting import ChronosForecaster


def simple(x):
    p = np.flatnonzero(np.isfinite(x))
    out = x.copy()
    if len(p):
        out[p[0] :] = np.interp(np.arange(p[0], len(x)), p, x[p])
    return out


def features(x, kind):
    p = np.flatnonzero(np.isfinite(x))
    scale = max(0.1, np.mean(np.abs(x[p])))
    z = np.zeros((len(x), 2), np.float32)
    if kind == "grid_gru":
        z[:, 0] = np.nan_to_num(simple(x)) / scale
        z[p, 1] = 1
        return z, len(x) - 1, 0.0, scale
    z[: len(p), 0] = x[p] / scale
    age = 0.0
    if kind == "time_gru":
        z[1 : len(p), 1] = np.log1p(np.diff(p))
        age = np.log1p(len(x) - 1 - p[-1])
    return z, len(p) - 1, age, scale


class SharedGRU(nn.Module):
    def __init__(self, horizon):
        super().__init__()
        size = CONFIG["hidden_size"]
        self.gru = nn.GRU(2, size, batch_first=True)
        self.head = nn.Linear(size + 1, horizon)

    def forward(self, x, last, age):
        seq, _ = self.gru(x)
        state = seq[torch.arange(len(x)), last]
        return self.head(torch.cat([state, age[:, None]], 1))


def train_predict(rows, kind, *, feature_fn=features):
    start = time.perf_counter()
    seed = CONFIG["seed"]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    good = [i for i, r in enumerate(rows) if np.isfinite(r["x"]).any()]
    arrays = zip(*(feature_fn(rows[i]["x"], kind) for i in good))
    x, last, age, scale = [
        torch.as_tensor(np.asarray(a), dtype=d)
        for a, d in zip(
            arrays, [torch.float32, torch.long, torch.float32, torch.float32]
        )
    ]
    truths = torch.as_tensor(
        np.stack([rows[i]["truth"] for i in good]), dtype=torch.float32
    )
    model = SharedGRU(truths.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=CONFIG["learning_rate"])
    train, val = [
        np.array([j for j, i in enumerate(good) if rows[i]["split"] == s])
        for s in ["train", "validation"]
    ]
    best, state, epoch = np.inf, None, None
    series = np.array([rows[good[j]]["stream"] for j in val])

    def predict(idx):
        return model(x[idx], last[idx], age[idx])

    for e in range(CONFIG["epochs"]):
        for idx in np.array_split(
            rng.permutation(train), int(np.ceil(len(train) / CONFIG["batch"]))
        ):
            out = predict(idx)
            truth = truths[idx] / scale[idx, None]
            valid = truth.isfinite()
            loss = (out[valid] - truth[valid]).abs().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            errors = torch.cat(
                [
                    (predict(j) * scale[j, None] - truths[j]).abs().nanmean(1)
                    for j in np.array_split(val, max(1, len(val) // 128))
                ]
            ).numpy()
            metric = np.mean([errors[series == s].mean() for s in np.unique(series)])
        if metric < best:
            best, state, epoch = metric, deepcopy(model.state_dict()), e + 1
    fit_time = time.perf_counter() - start
    model.load_state_dict(state)
    start = time.perf_counter()
    output = {}
    ids = [j for j, i in enumerate(good) if rows[i]["split"] != "train"]
    with torch.no_grad():
        for idx in np.array_split(ids, max(1, len(ids) // 128)):
            for j, y in zip(
                idx, (predict(idx) * scale[idx, None]).clamp_min(0).numpy()
            ):
                output[good[j]] = y
    return output, dict(
        fit_seconds=fit_time,
        infer_seconds=time.perf_counter() - start,
        epoch=epoch,
        parameters=sum(p.numel() for p in model.parameters()),
    )


class Bolt:
    def __init__(self):
        self.pipe = ChronosForecaster().pipeline
        self.cost = defaultdict(lambda: dict(calls=0, contexts=0, infer_seconds=0.0))

    def batch(self, contexts, horizon, stage):
        results = [None] * len(contexts)
        groups = defaultdict(list)
        for i, x in enumerate(contexts):
            first = np.flatnonzero(np.isfinite(x))[0]
            x = x[first:]
            groups[(len(x) + 15) // 16 * 16].append((i, x))
        for width, items in groups.items():
            for start in range(0, len(items), 128):
                chunk = items[start : start + 128]
                batch = np.full((len(chunk), width), np.nan, np.float32)
                for j, (_, x) in enumerate(chunk):
                    batch[j, -len(x) :] = x
                stamp = time.perf_counter()
                with torch.inference_mode():
                    pred = self.pipe.predict(
                        torch.from_numpy(batch), prediction_length=horizon
                    )[:, 4].numpy()
                if not np.isfinite(pred).all():
                    raise ValueError("Nonfinite Chronos prediction")
                cost = self.cost[stage]
                cost["infer_seconds"] += time.perf_counter() - stamp
                cost["calls"] += 1
                cost["contexts"] += len(chunk)
                for (i, _), y in zip(chunk, pred):
                    results[i] = y.clip(0)
        return results


def backfill(inputs, bolt):
    """One forward prediction per gap from its observed (raw) left prefix."""
    filled = [x.copy() for x in inputs]
    fallback = np.zeros(len(inputs), int)
    pending, dest = [], []
    for i, x in enumerate(inputs):
        p = np.flatnonzero(np.isfinite(x))
        for j, (left, right) in enumerate(zip(p, np.r_[p[1:], len(x)])):
            gap = right - left - 1
            if gap <= 0:
                continue
            if j == 0:
                filled[i][left + 1 : right] = x[left]
                fallback[i] += gap
            else:
                pending.append(x[: left + 1])
                dest.append((i, left + 1, right))
    if pending:
        horizon = max(b - a for _, a, b in dest)
        for (i, a, b), y in zip(dest, bolt.batch(pending, horizon, "backfill_gaps")):
            filled[i][a:b] = y[: b - a]
    return filled, fallback


def candidates(x):
    p = np.flatnonzero(np.isfinite(x))
    return [
        reconstruction(len(x) - 1, p, x[p], k, len(x))
        for k in ("locf", "linear", "smooth", "local_trend")
    ]


def ensemble(inputs, exacts, bolt, h, dataset, scales):
    # Replay historical forecasts inside each issued mask. Only retained exact
    # observations in this same history can subsequently enter feedback.
    requests, keys = [], []
    unit = 1 if dataset == "tycho" else 7
    for i, x in enumerate(inputs):
        t = len(x) - 1
        for u in [t] + list(range(t - h, max(-1, t - 12 * unit - 1), -unit)):
            prefix = x[: u + 1]
            if np.isfinite(prefix).sum() < (1 if u == t else 3):
                continue
            requests.extend(candidates(prefix))
            keys.append((i, u))
    pred = np.asarray(bolt.batch(requests, h, "four_candidates_and_feedback")).reshape(
        -1, 4, h
    )
    bank = defaultdict(dict)
    for (i, u), y in zip(keys, pred):
        bank[i][u] = y
    equal, fgr = [], []
    for i, x in enumerate(inputs):
        t = len(x) - 1
        current = bank[i].pop(t)
        p = np.flatnonzero(np.isfinite(x) & exacts[i])
        w = feedback_weights(
            t,
            [BacktestForecast(u, y) for u, y in bank[i].items()],
            p,
            x[p],
            eta=CONFIG["fgr_eta"],
            window_days=12 * unit,
            loss_scale=scales[i],
            max_backtests=None,
        )
        equal.append(current.mean(0))
        fgr.append(w.weights @ current)
    return equal, fgr
