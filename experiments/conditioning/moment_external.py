"""Apply the archived native MOMENT configuration on the expansion panels."""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from momentfm import MOMENTPipeline


def reconstruct(m, x):
    device = next(m.parameters()).device
    width = x.shape[1]
    pred = []
    with torch.inference_mode():
        for i in range(0, len(x), 64):
            g = x[i : i + 64]
            data = torch.zeros(len(g), 512, device=device)
            data[:, :width] = torch.as_tensor(np.nan_to_num(g), device=device)
            vis = torch.zeros_like(data, dtype=torch.long)
            vis[:, :width] = torch.as_tensor(np.isfinite(g), device=device)
            support = torch.zeros_like(vis)
            support[:, : ((width + 7) // 8) * 8] = 1
            pred.extend(
                m.reconstruction(x_enc=data[:, None], input_mask=support, mask=vis)
                .reconstruction[:, 0, :width]
                .cpu()
                .numpy()
            )
    return np.maximum(0, np.asarray(pred))


def run(folder):
    m = MOMENTPipeline.from_pretrained(os.environ["MOMENT_PATH"]).cuda().eval()
    for ds in ["tycho", "cdc"]:
        x = np.load(folder / f"{ds}_external_inputs.npz")["inputs"]
        pred = reconstruct(m, x)
        p = pd.read_csv(folder / f"{ds}_external.csv.gz", usecols=["window", "t"])
        p["moment"] = np.maximum(0, np.asarray(pred)[p.window, p.t])
        p.to_csv(folder / f"{ds}_external_moment.csv.gz", index=False)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
