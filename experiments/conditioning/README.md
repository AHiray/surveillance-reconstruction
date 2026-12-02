# Reproducing the observation-conditioning experiments

Start from the repository root and the [previous reconstruction environment](../reconstruction/README.md). The base weights, MOMENT checkpoint, paired training/validation predictions, original masked inputs and seed-37 LoRA weights come from that experiment. The two domain-specific LoRA checkpoints must exist in experiments/reconstruction/results. The extra CDC snapshot is experiments/routes/new_sites/observations.csv.gz (compressed SHA-256 3b935fb302ebbb4f91b591b2d1fa3e05a047db46dcc3b3a8b5f2fbfba2e8099a). Tycho and the original CDC snapshot hashes and model hashes are in the previous reconstruction archive. The recorded runs used float32 on A100 GPUs. No model download or remote inference is necessary once those dependencies are present.

Use fresh output directories. The main run refuses to overwrite an existing directory. The supplemental scoring and diagnostic commands write named files inside the output directory supplied. The archived results of this stage are in panel/.

```bash
export PYTHONPATH=src:/tmp/fgr-runtime:/tmp/recon-fm/lib
export MOMENT_PATH=/tmp/recon-fm/moment
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
exp=experiments/conditioning
out=/tmp/conditioning-replication
python "$exp/run_stage.py" --smoke --output "${out}-smoke"
python "$exp/run_stage.py" --output "$out"
python "$exp/representation.py" "$out" 37
python "$exp/representation.py" "$out" 89
python "$exp/moment_external.py" "$out"
python "$exp/check.py" "$out"
python "$exp/analyze.py" "$out"
python "$exp/matched.py" "$out"
python "$exp/plot.py" "$out"
```

## Data and checks

- Each domain has separate `*_archive.csv.gz` and `*_external.csv.gz` tables. Use the pair (window,t) within the same domain **and** table to join method outputs. The gap length and point offset are in calendar weeks (Tycho) or days (CDC). A zero gap length flags an edge with no opposite anchor. Inputs, not hidden truths, determine the internal/edge flag. The archive tables contain redundant `*_old` columns where an archived baseline was independently reconstructed to check exact alignment.
- `raw` is the unclipped median bidirectional prediction. `endpoint` is the previous correction on its original scale; `innovation` is the multi-observation correction minus the endpoint correction. Thus the frozen multi-point result before clipping is raw + endpoint + innovation. `extras` counts reports beyond the nearest anchor summed across directions. `F`, `R`, `opposite_F`, `opposite_R` are the individual directional median predictions at the hidden point and signed residuals at the known opposite anchor. They are undefined on single-sided gaps. `rough` and `z` use visible inputs and coordinates only.
- `*_fit.json` preserves both sets of fitted coefficients and validation selection. `*_messages*.json` records validation MAE for epochs zero through three. Companion paired CSVs preserve outputs at both training seeds. `*_external_moment.csv.gz` contains the native reconstruction baseline.
- `*_external_audit.csv` retains every nominated series, including zero eligible tiles. `*_external_inputs.npz` contains the actual masked inputs. check.py matched all external scores against rebuilt source records, checked tile separation and additional-series disjointness, and verified that changing hidden values and values outside the window left predictions identical. Changing the second visible right anchor changed the correction signal in the synthetic control. The full run verified archived bidirectional and corrected predictions with tolerance for float32 rounding.
- `metrics.csv` contains MAE/RMSE for all strata and peak magnitude/timing and trend accuracy for entire windows. Only exact artificially hidden reports count. Edge and length subsets are subsets of points. `paired.csv` uses first minus second site-macro MAE, including bootstrap limits and numbers of improving/worsening sites. `mechanism.csv` averages within-series rank correlations for groups with at least five instances and variation in both variables. These repeated masks do not represent independent replication. Refer to the research report for units, selection and limitations.

[Research report](REPORT.md) · [Design and cohort rules](DESIGN.md)
