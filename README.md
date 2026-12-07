# From Forecasting to Reconstruction: Evaluating Time Series Foundation Models for Epidemic Surveillance

The final study evaluates how observations on both sides of a gap constrain weekly measles reconstruction, what long histories contribute, and whether filling naturally sparse wastewater histories improves a fixed downstream forecast.

- [Final course report](paper/final_study/report.pdf) and [presentation slides](paper/final_study/presentation.pdf)
- [Evidence by research question](experiments/final_study/EVIDENCE.md) and [CDC application data, forecasts and reproduction commands](experiments/final_study/README.md)

## Earlier wastewater forecasting study

A research benchmark for SARS-CoV-2 wastewater forecasting and recognition of measured rises. The main results cover every eligible original CDC, San José and Swiss test site, with Oregon reported separately as a locked-method validation cohort. **FGR does not consistently beat equal weighting or raw Chronos.** A simple local-level filter is strong; combining it with Chronos improves error against neural controls on an additional Oregon cohort but has not established uniformly better surveillance.

## Start here

- [Research progress](docs/RESEARCH_PROGRESS.md): matched-mask route comparisons and the reconstruction-aware forecasting study.

- [Earlier wastewater paper](paper/main.pdf): questions, methods, findings and failure analysis.
- [Numerical supplement](paper/supplement.pdf): separate forecast-horizon and input-history tables, data statistics and limitations.
- [Methods](docs/METHODS.md): what each method does and where it is implemented.
- [Reproduction guide](docs/REPRODUCIBILITY.md): offline checks, fresh inference and historical replay boundaries.
- [Data and attribution](docs/DATA.md): sources, targets, cohort definitions and reuse notices.

This is a curated publication package. Scientific modules are preserved byte-for-byte from the measured experiments; cleanup removes workspace clutter and adds entry points, documentation and tests rather than changing tested algorithms. No model weights, private files, raw observations, Python environments or forecast caches are bundled. Measured summary CSVs are included for offline inspection and paper reproduction.

## Quick start: no model or data download

Python 3.12 is recommended (3.11+ supported by the package declaration).

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests -v
python examples/demo.py
python scripts/reproduce_paper.py
```

The demo uses synthetic weekly samples and is **not** evidence for the paper. Unit tests check information boundaries, numerical behavior, fixed labels and isolated runner logic. Paper reproduction verifies bundled evidence hashes and regenerates the sparsity and site-level figures and tables without inference or network access. It does not independently validate how the archived predictions were generated.

## Optional: fresh local forecasting

```sh
python -m pip install -r requirements-forecast.txt
python scripts/run_local_benchmark.py --download --smoke
```

This explicitly downloads public data and the pinned Chronos-Bolt Small model, then runs a small original-benchmark check. For the full original experiment, omit `--smoke`. CPU inference is supported; there is no paid service. Downloads require network access and the model downloader checks for at least 3 GiB free. Use a new checkout/workspace: the historical runners write `data/` and `results/`.

Fresh public data can differ from archived snapshots. This workflow is not claimed to reproduce the historical adaptive research sequence or new-site lock. See [reproduction levels and advanced entry points](docs/REPRODUCIBILITY.md) before running blends, confirmation or context replay. We tested the offline release workflow; we did not redownload all data and rerun inference during the editorial revision.

## What was tested?

| Experiment | Input history | Forecast horizon | Reporting lag |
|---|---|---|---|
| Original benchmark | 256 days | 7 and 14 days ahead | 0, 2, 7 days |
| Later blends / Oregon | 256 days | 14 days ahead | 0 days |
| History sensitivity | 28, 56, 112, 256 days | 14 days ahead | 0 days |

Sampling conditions are native reporting, weekly thinning and recurrent three-week outages. Shorter histories were **not** evaluated at the seven-day forecast horizon. The same frozen neural backbone is used throughout. “Raw Chronos” means cleaned/log-transformed reports with absent dates left missing; it is not raw laboratory data.

## Repository map

| Path | Purpose |
|---|---|
| `src/wastewater_fgr/` | Reconstruction, forecasting, feedback, flow and evaluation |
| `scripts/run_local_benchmark.py` | Explicit fresh-data original-benchmark workflow |
| `scripts/reproduce_paper.py` | Offline paper tables/figure from measured summaries |
| `scripts/run_ideation*.py`, `context_components.py` | Tracked later methods and advanced replay |
| `configs/` | Original experimental settings |
| `tests/` | Offline synthetic scientific tests |
| `integration_tests/` | Snapshot-dependent checks, requiring matching raw data |
| `evidence/` | Measured summaries and checksums; no individual forecast cache |
| `archive/` | Historical locks/selection records for audit, not fresh-run defaults |
| `paper/` | Self-contained LaTeX, vector figures and compiled deliverables |

## Interpretation

The target is measured wastewater viral signal, not infections or a clinical outbreak. San José is one series from one plant; CDC is a selected cohort, not the full national database; Oregon is an additional cohort within the CDC source. Testing after inspecting outcomes is exploratory. A lower MAE does not guarantee fewer missed rises, matched alarm burden or earlier outbreak detection.

The code has not been pushed or published automatically. This package does not assign an open-source license on the authors' behalf; dependency and data-provider terms remain separate. See [attribution and rights](NOTICE.md).
# surveillance-reconstruction
