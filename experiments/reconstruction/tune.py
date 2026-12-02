"""Rank-four query/value updates trained directly on the residual-corrected reconstruction."""

import os
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from chronos import BaseChronosPipeline
from torch import nn


class LowRank(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.down = nn.Linear(
            base.in_features, 4, bias=False, device=base.weight.device
        )
        self.up = nn.Linear(4, base.out_features, bias=False, device=base.weight.device)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.base(x) + self.up(self.down(x))


def encode(inputs, points, device):
    width = inputs.shape[1]
    left = np.full((len(points), width), np.nan, np.float32)
    right = left.copy()
    info = []
    for i, (w, t) in enumerate(zip(points.window, points.t)):
        x = inputs[w]
        o = np.flatnonzero(np.isfinite(x))
        lo, hi = o[o < t], o[o > t]
        a, b = lo[-1] if len(lo) else -1, hi[0] if len(hi) else width
        f = x[lo[0] : a + 1] if len(lo) else np.zeros(1)
        r = x[b : hi[-1] + 1][::-1] if len(hi) else np.zeros(1)
        left[i, -len(f) :], right[i, -len(r) :] = f, r
        z = (t - a) / (b - a) if len(lo) and len(hi) else float(not len(lo))
        info.append([t - a - 1, b - t - 1, min(width - 1, b - a - 1), z, f[-1] + r[-1]])
    return [
        torch.as_tensor(arr, device=device)
        for arr in (left, right, np.asarray(info, np.float32))
    ]


def predict(model, encoded, ids):
    l, r, v = (a[ids] for a in encoded)
    f, r = model(context=torch.cat([l, r])).quantile_preds[:, 4].chunk(2)
    j = torch.arange(len(ids), device=f.device)
    k, h, d = v[:, :3].long().T
    z, anchors = v[:, 3:].T
    return (
        (1 - z) * f[j, k] + z * r[j, h] + z * (1 - z) * (anchors - f[j, d] - r[j, d])
    ).clamp_min(0)


def fit(folder, ds):
    seed = int(os.environ.get("RECON_TRAIN_SEED", "37"))
    suffix = "" if seed == 37 else f"_seed{seed}"
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = "cuda"
    model = BaseChronosPipeline.from_pretrained(
        "models/chronos-bolt-small", device_map=device, torch_dtype=torch.float32
    ).model.eval()
    model.requires_grad_(False)
    for mod in list(model.modules()):
        if all(
            isinstance(getattr(mod, k, None), nn.Linear) for k in ("q", "v", "k", "o")
        ):
            for name in ("q", "v"):
                setattr(mod, name, LowRank(getattr(mod, name)))
    params = {k: v for k, v in model.named_parameters() if v.requires_grad}
    opt = torch.optim.AdamW(params.values(), lr=0.0005)
    df = pd.read_csv(folder / f"{ds}_points.csv.gz")
    enc = encode(np.load(folder / f"{ds}_inputs.npz")["inputs"], df, device)
    truth = torch.tensor(df.truth.values, dtype=torch.float32, device=device)
    train = df[df.split == "train"]
    valid = df[df.split == "validation"]

    def evaluate(ids):
        with torch.no_grad():
            return np.concatenate(
                [
                    predict(model, enc, g).cpu().numpy()
                    for g in np.array_split(ids, int(np.ceil(len(ids) / 128)))
                ]
            )

    chk = valid.index.to_numpy()[:128]
    assert np.allclose(evaluate(chk), df.corrected[chk], atol=0.01, rtol=1e-4)
    best, checkpoint = np.inf, None
    stats = []
    for epoch in range(4):  # includes frozen candidate
        if epoch:
            groups = train.groupby("series")
            ids = np.concatenate(
                [
                    rng.choice(g.index, max(1, 2048 // len(groups)), replace=True)
                    for _, g in groups
                ]
            )
            rng.shuffle(ids)
            for chunk in np.array_split(ids, int(np.ceil(len(ids) / 64))):
                opt.zero_grad()
                (predict(model, enc, chunk) - truth[chunk]).abs().mean().backward()
                torch.nn.utils.clip_grad_norm_(list(params.values()), 1.0)
                opt.step()
        val = evaluate(valid.index.to_numpy())
        score = (valid.truth - val).abs().groupby(valid.series).mean().mean()
        stats.append(float(score))
        if score < best:
            best = score
            checkpoint = {k: v.detach().clone() for k, v in params.items()}
    model.load_state_dict(checkpoint, strict=False)
    result = df[["window", "t"]].copy()
    result["lora"] = evaluate(df.index.to_numpy())
    result.to_csv(folder / f"{ds}_lora{suffix}.csv.gz", index=False)
    torch.save(
        {k: v.cpu() for k, v in checkpoint.items()}, folder / f"{ds}_lora{suffix}.pt"
    )
    (folder / f"{ds}_lora{suffix}.json").write_text(
        json.dumps(
            dict(
                validation=stats,
                epoch=int(np.argmin(stats)),
                parameters=sum(v.numel() for v in params.values()),
            ),
            indent=2,
        )
    )
    print(ds, stats, flush=True)


if __name__ == "__main__":
    for dataset in sys.argv[2:]:
        fit(Path(sys.argv[1]), dataset)
