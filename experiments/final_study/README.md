# Final study and CDC application

[Course report](../../paper/final_study/report.pdf) · [Slides](../../paper/final_study/presentation.pdf) · [Historical evidence by research question](EVIDENCE.md) · [Locked CDC design](CDC_DESIGN.md)

The report draws its Tycho estimates from archived experiments. The new computation evaluates the retained joint residual estimator as an input to a fixed CDC wastewater forecaster. The cohort contains 12 previously unused physical sites, eight in Illinois. Independence is at the site level. Other project cohorts used overlapping calendar years. Sample collection dates stand in for availability because the archived release has no historical publication vintages.

## Tycho Main Results and Ablation Study

[Seven-method benchmark, four Chronos ablations, paired predictions and reproducibility](benchmark/README.md). Both original external periods are included for all gaps and long internal gaps.

## Reproduce the CDC application from the archived snapshot

Run from the repository root with NumPy, pandas, SciPy, Matplotlib, PyTorch and Chronos installed. The archived inference code uses Chronos Forecasting 1.5.3, a local copy of amazon/chronos-bolt-small in models/chronos-bolt-small, and the archived daily training masks in experiments/reconstruction/results. See the [project environment guide](../../docs/REPRODUCIBILITY.md) for model setup. The execution environment here provided Chronos under /tmp/fgr-runtime. An installed copy also works.

```bash
export PYTHONPATH="src:/tmp/fgr-runtime:${PYTHONPATH:-}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
exp=experiments/final_study
out=$(mktemp -d)
python "$exp/application.py" "$out/smoke" --smoke
python "$exp/application.py" "$out/full" --snapshot "$exp/snapshot"
python "$exp/verify.py" "$out/full" "$exp/snapshot"
python "$exp/exhibits.py"
```

The smoke run uses two origins and a subset of calibration windows. The full run estimates the daily lag correlation on 103 original pre-2024 training tiles from 23 other sites using 14,468 directional paths. It uses the previously selected 5% shrinkage. The model runs in float32 and uses CUDA when available. The verifier checks calendar alignment, exact future labels, saved inputs and summaries, and repeats inference at an origin after changing later observations. The exhibits script reads the canonical archived results. [TeX build instructions](../../paper/final_study/README.md)

## Inputs, outputs and interpretation

- [Selection](snapshot/selection.json), [cleaning counts](snapshot/cleaning.csv) and [request manifest](snapshot/manifest.json) describe the cohort and exact requests. The [cleaned snapshot](snapshot/observations.csv.gz) has SHA-256 7be8e6d2c5e4d4cde384a24557a0bae1cd7fdfe0c7edc5100af9907ba281ba4c. To repeat acquisition, give acquire.py a fresh output directory inside the repository. A fresh CDC download can contain revisions.
- [Origin audit](application/audit.csv) covers eligible and ineligible origins. [Paired forecasts](application/forecasts.csv.gz) contains one row per site, origin and exact future observation. [Historical inputs](application/inputs.npz) and [fitted correlation](application/fit.json) allow replay of each variant. The column chord_same_edges uses linear interiors with the same one-sided Chronos edge estimates as the joint method.
- [Overall and period scores](application/scores.csv), [paired differences](application/pairs.csv) and [site scores](application/site_mae.csv) use the same eligible targets across methods. Average daily absolute errors within origin, average origins within site, then weight sites equally. RMSE takes the square root of the mean squared error within site before averaging sites. Paired intervals resample sites 4,000 times with seed 37. Reported nondetects can contribute a half-detection-limit history proxy. Only exact measurements enter the scoring denominator.
- The new panel tests 14-day forecasts under native sampling. Its results do not establish the accuracy of reconstructed values at days that were never sampled. Results for previously used cohorts and the separate Tycho imputation benchmarks retain their original scope.
