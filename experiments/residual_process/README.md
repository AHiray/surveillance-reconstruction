# Replication

Use the existing Tycho Level 2 v1.1.0 snapshot, Chronos-Bolt-small weights, archived reconstruction training inputs, prior residual-stage predictions and seed-37 LoRA weights. Package versions and model checksums are documented in the [reconstruction environment](../reconstruction/README.md). The new code uses those assets read-only. The recorded run used an A100 and float32. The source digest is in panel/snapshot.sha256.

Run these commands from the repository root. Set the GPU index to an available device. Use a fresh output directory. The develop stage refuses an existing destination; the final stage refuses to replace its predictions.

```bash
export PYTHONPATH=src:/tmp/fgr-runtime CUDA_VISIBLE_DEVICES=3 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
exp=experiments/residual_process
out=/tmp/residual-process-replication
python "$exp/experiment.py" develop "$out"
python "$exp/experiment.py" combine "$out"
python "$exp/experiment.py" final "$out"
python "$exp/check.py" "$out"
python "$exp/score_panel.py" "$out"
```

- model.json contains the 26-lag empirical second-moment correlation profile, the chosen diagonal shrinkage and its validation search. choice.json records the frozen versus LoRA prior choice before external scoring. The two validation CSVs join on (window,t). The learning step estimates correlation on train-only residuals; the Brownian comparator updates no parameters.
- final.csv.gz contains one row per artificially hidden report instance, with every method, truth, coordinates, site, year-block start, mask seed/type/rate and gap features. Its (window,t) key indexes inputs.npz. Gap zero denotes an edge. The columns F, R, opposite_F and opposite_R are diagnostic quantities inherited from the previous stage. `outside` is a post-hoc truth-derived stratum never passed to inference. `process` and `combined` use the empirical covariance with frozen versus tuned medians. `nearest` uses only the nearest opposite anchor. `hybrid` uses archived LoRA internally and the frozen model on edges.
- Coverage reports unique scored dates, distinct tiles, and repeated masking instances separately. metrics.csv contains the equal-site MAE/RMSE overall and by length, mask type and rate. Peaks and trends use the previous scoring definitions, restricted to the hidden positions in that row's subset. Peak timing uses the earliest maximizing week, excluding flat target sets; trend compares successive scored reports, excluding true ties. pairs.csv reports site-paired MAE differences and 4,000 site bootstrap replicates, with seed 37. long_sites.csv exposes individual site means. shape.csv measures within-site Spearman correlation of departures from linear interpolation. All units are weekly counts except peak timing (weeks), trend accuracy and correlations.
- check.py rebuilds the final report values and inputs from the Tycho snapshot, checks nonoverlap and period boundaries, and checks positive definiteness of the empirical kernel. It also perturbs hidden and out-of-window observations in a synthetic reconstruction, then changes the second visible opposite anchor. The archived run verified 15,928 final label instances.

[Locked design](DESIGN.md) · [Findings](REPORT.md)
