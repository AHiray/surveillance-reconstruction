# Matched reconstruction benchmark

The [main results and four-stage ablation](../../../paper/final_study/report.pdf) use the originally specified external panels of the joint estimator. Both periods had been viewed before this baseline completion. Periods used elsewhere for shape decomposition, longer contexts, other diseases or downstream forecasting have different protocols. [Selection and scoring design](DESIGN.md)

We reused the exact linear, PCHIP, Kalman, bidirectional, endpoint and joint predictions. Forward Chronos was recovered from the archived forward medians inside gaps, the unmodified forward forecast on trailing edges, and the original nearest-report fallback on leading edges. Mean, GP and MOMENT were evaluated on the archived input tensor. GP tuning used only development data. MOMENT used the model revision and inference masks in the [reconstruction environment guide](../../reconstruction/README.md).

- [Paired point predictions](results/predictions.csv.gz) include every target from both periods. Within this file the key is (window, t). The left column identifies the preceding visible index or −1 for a leading gap. A gap identifier is (window, left).
- [Scores](results/scores.csv) include MAE, RMSE and absolute gap-mean error. Point metrics weight scored instances equally within each state. RMSE takes the square root within state. Level MAE weights distinct gaps equally within state. All three then weight states equally. An artificially hidden report may be scored under multiple masks.
- [GP development scores](results/gp_selection.csv) record the full training grid and validation shortlist. The “mean” baseline has no fitted parameters. The Kalman variance ratio was fixed at 1/7 in the original project.
- Both the unmodified external point keys and old archived metrics are checked. The verifier also checks MOMENT and forward-Chronos inference against archived development predictions and compares GP conditioning weights to an independent constrained solve.

From the repository root, use the environment and pinned local weights in the reconstruction guide. Supply a fresh results directory.

```bash
export PYTHONPATH="src:/tmp/fgr-runtime:/tmp/recon-fm/lib"
export MOMENT_PATH=/tmp/recon-fm/moment OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
exp=experiments/final_study/benchmark
out=$(mktemp -d)/scores
python "$exp/run.py" "$out"
python "$exp/verify.py" "$out"
python experiments/final_study/exhibits.py
```

The exhibits script reads the canonical results under this directory. The CDC application and historical studies keep their original outputs.

## Paired uncertainty

Run `python experiments/final_study/benchmark/paired.py` to regenerate the [paired MAE and RMSE intervals](results/paired_intervals.csv) from saved point predictions. Differences are joint minus reference, in weekly cases. Each draw resamples jurisdictions with replacement, carrying both methods and all their masks together. We used 4,000 draws with seed 37 and report pointwise percentile intervals conditional on each period and the fitted models. The script also verifies the seven-method rankings against the archived scores and reproduces the four original Kalman MAE intervals. These intervals omit regional dependence and model-fitting uncertainty.
