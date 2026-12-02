# Reproduce the context ablation

Use the previous [information availability environment](../information/README.md), repository-root models/chronos-bolt-small checkpoint and Project Tycho Level 2 v1.1.0 snapshot. The runner verifies the snapshot digest against the previous pinned cohort file. No network model service or parameter training is required. Start from the repository root. Use a fresh output path; primary runs refuse existing destinations.

```bash
export PYTHONPATH=src:/tmp/fgr-runtime CUDA_VISIBLE_DEVICES=2 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
exp=experiments/global_local
out=/tmp/global-local-replication
python "$exp/context.py" pilot "$out/pilot"
python "$exp/analyze.py" "$out/pilot"
python "$exp/context.py" test "$out/evaluation" --pilot "$out/pilot"
python "$exp/analyze.py" "$out/evaluation"
python "$exp/check.py" pilot "$out/pilot"
python "$exp/check.py" test "$out/evaluation"
python "$exp/coverage.py" pilot "$out/pilot"
python "$exp/coverage.py" test "$out/evaluation"
python "$exp/plot.py"
```

The plot command reads the archived directories alongside the script. The design and pilot decision are preserved in DESIGN.md and pilot/gate.json. Audit rows enumerate all candidate site/month/lengths, including zero-eligible cells. points.csv.gz contains the window id, state, period, calendar start, start month, gap length, week offset h (zero based), hidden report, arm, permutation seed and both predictions. Join on (window,h) within a panel and specify the intervention and seed; repeat appearances of the same calendar report under two gap lengths do not provide independent replication. Deterministic interventions have seed zero. Remote timestamps are unaltered. Seasonal bins follow a fixed 52-week calendar anchored to the start of the Tycho weekly grid, 1940-01-06. They are approximate annual phase bins, not calendar months. One block in the block-permutation arm contains four observed reports, potentially spanning more than four calendar weeks.

scores.csv, sites.csv and pairs.csv contain equal-site metrics, site-level errors and paired differences. Seeds are averaged **after** scoring each draw. RMSE is the average of site RMSEs (then averaged over draws); level, slope and curvature sum to site-macro MSE. Pairs include descriptive 95% percentile intervals over 4,000 site resamples (seed 37). Subsets matched8 and matched12 include the same sites/origins and the same exact target dates (first 8 weeks); their right-side contexts differ by design. interventions.csv records how many remote values actually changed. The check command rebuilds target panels, checks all arms and seeds against the source, and tests invariance of masks, empirical distributions and seasonal bin means where applicable, plus isolation of the source window from target and post-cutoff perturbations.

[Research report](REPORT.md) · [Design record](DESIGN.md)
