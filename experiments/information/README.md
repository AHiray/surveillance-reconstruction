# Reproduce the information-availability experiment

From the repository root, use the same Tycho v1.1.0 CSV, local Chronos-Bolt-small weights and [previous Python environment](../reconstruction/README.md). The SHA-256 of the parsed source file and the state lists are in evaluation/cohort.json. No fitting of a foundation model or network access is required. The model uses float32, and the archived run used an A100.

```bash
export PYTHONPATH=src:/tmp/fgr-runtime OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
exp=experiments/information
out=/tmp/information-replication
python "$exp/information.py" dev "$out/development"
python "$exp/score.py" "$out/development"
python "$exp/information.py" final "$out/evaluation"
python "$exp/score.py" "$out/evaluation"
python "$exp/check.py"
python "$exp/sensitivity.py"
python "$exp/plot.py"
```

Use a fresh destination for the primary runs. check.py validates the archived panels next to the scripts. sensitivity.py and plot.py regenerate the named supplemental files next to the scripts. Each points.csv.gz has one row per (window,h,length); h is the zero-based offset from the first hidden Saturday. The three length-specific controls (reversed_remote, peer and reversed_peer) are populated only at their designated lengths. Repeating targets over lengths is intentional. All other predictions are finite at every target. audit.csv includes nominated sites with zero retained windows. Calendar dates/offsets, state list, mask rules, snapshot and model fully determine the inputs.

scores.csv reports site-equal MAE, site-equal RMSE, site-equal MSE and the additive MSE components in squared counts, overall and for each gap size. Peak timing is distance in weeks between the first maximizing hidden dates (only nonflat true gaps), and peak magnitude uses all gaps. pairs.csv gives first minus second differences, site win counts and 95% percentile intervals for paired MAE (seed 37). support.csv gives absolute denominators, direct year-lag availability before interpolation fallback and donor support. The same-target sensitivity CSV retains the extra remote mean or reversed values at original observed timestamps; the separate primary 156-week reversal reverses the entire remote array including missingness. See [design](DESIGN.md) and [report](REPORT.md).
