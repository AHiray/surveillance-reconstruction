"""Reconstruct one 26-week window from frozen directional quantile forecasts."""

import argparse
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def project(median, scale, observed, missing, values, correlation):
    error = (values - median[observed]) / scale[observed]
    alpha = np.linalg.solve(correlation[np.ix_(observed, observed)], error)
    return median[missing] + scale[missing] * (
        correlation[np.ix_(missing, observed)] @ alpha
    )


def fill(x, predict, rho, shrink):
    x = np.asarray(x, dtype=float)
    o = np.flatnonzero(np.isfinite(x))
    if x.shape != (26,) or not len(o) or np.isinf(x).any():
        raise ValueError(
            "Supply 26 weekly values with at least one visible report; use null for missing."
        )
    t = np.arange(len(x))
    k = (1 - shrink) * np.asarray(rho)[np.abs(t[:, None] - t)] + shrink * np.eye(len(x))
    y = x.copy()
    for a, b in zip(np.r_[-1, o], np.r_[o, len(x)]):
        h = np.arange(a + 1, b)
        if not h.size:
            continue
        if a >= 0:
            m, s = predict(x[o[0] : a + 1])
            f = m[h - a - 1]
            if b < len(x):
                q = o[o >= b]
                f = project(m, s, q - a - 1, h - a - 1, x[q], k)
        if b < len(x):
            m, s = predict(x[b : o[-1] + 1][::-1])
            r = m[b - h - 1]
            if a >= 0:
                q = o[o <= a][::-1]
                r = project(m, s, b - q - 1, b - h - 1, x[q], k)
        if a < 0:
            value = r
        elif b == len(x):
            value = f
        else:
            z = (h - a) / (b - a)
            value = (1 - z) * f + z * r
        y[h] = np.maximum(value, 0)
    return y


def key(x):
    return json.dumps([None if np.isnan(v) else float(v) for v in x])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--window",
        help="JSON file containing 26 counts or nulls (uses local Chronos weights)",
    )
    parser.add_argument("--model", help="Path to the Chronos-Bolt Small checkpoint")
    args = parser.parse_args()
    cfg = json.loads((HERE / "correlation.json").read_text())
    if args.window:
        if not args.model:
            parser.error("--window requires --model")
        from chronos import BaseChronosPipeline
        import torch

        model = BaseChronosPipeline.from_pretrained(
            args.model, device_map="cpu", torch_dtype=torch.float32
        )
        x = np.array(json.loads(Path(args.window).read_text()), dtype=float)

        def predict(context):
            inp = np.full((1, 26), np.nan, dtype=np.float32)
            inp[0, -len(context) :] = context
            q = model.predict(torch.from_numpy(inp), prediction_length=26)[
                0, [1, 4, 7]
            ].numpy()
            return q[1], np.maximum(1, (q[2] - q[0]) / 2)

    else:
        demo = json.loads((HERE / "example.json").read_text())
        x = np.array(demo["window"], dtype=float)

        def predict(context):
            return np.asarray(demo["directional_forecasts"][key(context)])

    y = fill(x, predict, cfg["rho"], cfg["shrink"])
    if not args.window:
        t = np.array(demo["hidden_weeks"])
        np.testing.assert_allclose(
            y[t], demo["archived_joint"], atol=0.002, rtol=0.0001
        )
        print("Connecticut validation example. Week counts start at zero.")
        print("week    reported    reconstructed")
        for h, truth in zip(t, demo["hidden_truth"]):
            print(f"{h:4d} {truth:11.0f} {y[h]:16.2f}")
    else:
        print(json.dumps(y.tolist()))


if __name__ == "__main__":
    main()
