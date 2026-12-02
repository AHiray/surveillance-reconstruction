# Replication and data dictionary

Run from the repository root, using the previous [Tycho reconstruction environment](../reconstruction/README.md) and the [frozen residual model](../residual_process/README.md). The data source is Project Tycho Level 2 v1.1.0; its SHA-256 is recorded in ../residual_process/panel/snapshot.sha256. This stage used local Chronos-Bolt-small weights and an A100. No CDC records or external model service are used.

```bash
export PYTHONPATH=src:/tmp/fgr-runtime CUDA_VISIBLE_DEVICES=2 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
exp=experiments/dynamic_information
out=/tmp/dynamic-information-replication
python "$exp/oracle.py"
python "$exp/study.py" prepare "$out"
python "$exp/study.py" final "$out"
python "$exp/shape_probe.py" "$out"
python "$exp/evaluate.py" "$out"
python "$exp/decompose.py" "$out"
python "$exp/visible.py" "$out"
python "$exp/semisynthetic.py" "$out"
python "$exp/semisynthetic.py" "$out" --dense
python "$exp/check.py" "$out"
```

Use a fresh output directory. The prepare and final stages protect the primary outputs against accidental overwrite. oracle.py regenerates development_oracle.csv beside the script. Other follow-up commands write their summaries inside the specified directory.

- Qualification, cohorts and audit files show pre-1966 eligibility, selected state–disease pairs and retention by test period. Multiple masks of a tile never cross time splits. Old training, validation and diagnostic reviews are distinguished in the report.
- final.csv.gz contains observed artificial targets, statistical and frozen-model predictions, fixed blends, the scalar probes and visible spread. Rows join to final_heads.csv.gz by (window,t) for long internal gaps. inputs.npz stores the actual retained calendar inputs, NaN denoting unavailable. Window IDs are panel-specific.
- process is the previous joint residual estimator. adaptive is the prior study's adaptive multi-observation correction. equal averages process and Kalman. The two scalar probes have identical one-parameter budgets. dynamic_head and stat_head are the same two-basis, twelve-parameter direct residual model, conditioned respectively on a Chronos or PCHIP shape proposal. Frozen model sizes differ. Both train on archived masked points, with mean-centered targets, site-balanced squared loss, ridge penalty equal to .01 times the mean diagonal of the design Gram matrix, and final nonnegative predictions. Their input basis is computed across the entire calendar gap before extracting evaluation positions.
- long_gap_errors.csv.gz has one row per masked long gap, including number of scored weeks, actual calendar gap width, per-route MAE, observed forecast disagreement, and relative quantile spread where computed. oracle_summary.csv is per-period and per-length, not pointwise winner selection. Strict ties choose Kalman. All tables report MAE at the original illness-specific scale, first computed within sites, then equally weighted. The Oracle gain is relative to the better fixed route in that same panel.
- metrics.csv contains MAE/RMSE and centered MAE. Peak magnitude compares maxima on artificially hidden positions, timing in weeks compares earliest maximizing dates, excluding flat truth sets; trend is sign agreement between successive scored reports within a gap, excluding true ties. For irregularly reported weeks the elapsed calendar time can exceed one week between these reports. The exact MSE decomposition projects each gap onto its mean and centered calendar time and assigns remaining squared divergence to curvature. Synthetic targets carry known constructed intensity; real reports do not measure latent incidence.
- development_oracle.csv, paired.csv, uncertainty.csv, visible_shape.csv and mse_components.csv contain the separate diagnostics. synthetic*, semisynthetic* and dense_semisynthetic* distinguish purely synthetic, complete real template and dense incomplete real template simulations. Both types of semi-synthetic run use seeds 37 and 89; the dense restriction is a post-hoc sensitivity check. Use the report for the reason and the exact support counts.

[Design record](DESIGN.md) · [Research report](REPORT.md)
