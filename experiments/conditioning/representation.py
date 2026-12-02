"""Inject a low-rank message before Bolt's output head; self-message control."""

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from run_stage import ARCHIVE, old, tune, BaseChronosPipeline


def latent(model, x, p):
    l, r, info = tune.encode(x, p, model.device)
    states, locs, scales = [], [], []
    with torch.no_grad():
        for a in range(0, len(p), 128):
            ctx = torch.cat([l[a : a + 128], r[a : a + 128]])
            hid, (loc, scale), emb, mask = model.encode(ctx)
            dec = model.decode(emb, mask, hid)
            states.append(torch.stack(dec.reshape(len(ctx), -1).chunk(2), dim=1))
            locs.append(torch.cat(loc.reshape(-1, 1).chunk(2), dim=1))
            scales.append(torch.cat(scale.reshape(-1, 1).chunk(2), dim=1))
    return [torch.cat(v) for v in [states, locs, scales]] + [info]


def forward(model, layer, inputs, ids, cross):
    s, loc, scale, info = [a[ids] for a in inputs]
    delta = layer(s.flip([1]) if cross else s)
    p = model.output_patch_embedding(s + delta).reshape(len(s), 2, 9, -1)[:, :, 4]
    f, r = (p * scale[:, :, None] + loc[:, :, None]).unbind(1)
    k, h, d = info[:, :3].long().T
    z, anc = info[:, 3:].T
    ix = torch.arange(len(s), device=s.device)
    return (
        (1 - z) * f[ix, k] + z * r[ix, h] + z * (1 - z) * (anc - f[ix, d] - r[ix, d])
    ).clamp_min(0)


def run(folder, ds, seed):
    model = (
        BaseChronosPipeline.from_pretrained(
            str(old.ROOT / "models/chronos-bolt-small"),
            device_map="cuda",
            torch_dtype=torch.float32,
        )
        .model.eval()
        .requires_grad_(False)
    )
    frames = {}
    for name in ["archive", "external"]:
        df = pd.read_csv(folder / f"{ds}_{name}.csv.gz")
        path = (
            ARCHIVE / f"{ds}_inputs.npz"
            if name == "archive"
            else folder / f"{ds}_external_inputs.npz"
        )
        q = df[df.gap > 0].reset_index(drop=True)
        frames[name] = (df, q, latent(model, np.load(path)["inputs"], q))
    _, dev, inputs = frames["archive"]
    valid = dev[dev.split == "validation"]
    groups = dev[dev.split == "train"].groupby("series")
    y = torch.tensor(dev.truth.to_numpy(), dtype=torch.float32, device="cuda")
    log = {}
    for cross, key in [(False, "self_message"), (True, "cross_message")]:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        width = inputs[0].shape[-1]
        layer = nn.Sequential(
            nn.Linear(width, 8, bias=False), nn.Tanh(), nn.Linear(8, width, bias=False)
        ).cuda()
        nn.init.zeros_(layer[-1].weight)
        opt = torch.optim.AdamW(layer.parameters(), lr=0.001)

        def evaluate(tensors, idx):
            with torch.no_grad():
                return np.concatenate(
                    [
                        forward(model, layer, tensors, g, cross).cpu().numpy()
                        for g in np.array_split(idx, int(np.ceil(len(idx) / 256)))
                    ]
                )

        np.testing.assert_allclose(
            evaluate(inputs, valid.index[:128]),
            valid.corrected.iloc[:128],
            atol=0.002,
            rtol=0.00002,
        )
        scores = []
        for epoch in range(4):
            if epoch:
                ids = np.concatenate(
                    [
                        rng.choice(g.index, max(1, 2048 // len(groups)))
                        for _, g in groups
                    ]
                )
                rng.shuffle(ids)
                for batch in np.array_split(ids, int(np.ceil(len(ids) / 64))):
                    opt.zero_grad()
                    (
                        forward(model, layer, inputs, batch, cross) - y[batch]
                    ).abs().mean().backward()
                    torch.nn.utils.clip_grad_norm_(layer.parameters(), 1.0)
                    opt.step()
            error = (
                (valid.truth - evaluate(inputs, valid.index))
                .abs()
                .groupby(valid.series)
                .mean()
                .mean()
            )
            if not scores or error < min(scores):
                best = {k: v.detach().clone() for k, v in layer.state_dict().items()}
            scores.append(float(error))
        layer.load_state_dict(best)
        for df, q, tensors in frames.values():
            df[key] = df.corrected.copy()
            df.loc[df.gap > 0, key] = evaluate(tensors, q.index)
        log[key] = scores
    for label, (df, _, _) in frames.items():
        df[["window", "t", "self_message", "cross_message"]].to_csv(
            folder / f"{ds}_{label}_messages{seed}.csv.gz", index=False
        )
    (folder / f"{ds}_messages{seed}.json").write_text(json.dumps(log, indent=2))


if __name__ == "__main__":
    for ds in ["tycho", "cdc"]:
        run(Path(sys.argv[1]), ds, int(sys.argv[2]))
