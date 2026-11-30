# Reproduction levels

## 1. Offline checks and paper reproduction (tested in the release)

After installing the package, run:

```sh
python -m unittest discover -s tests -v
python examples/demo.py
python scripts/reproduce_paper.py
```

These require no raw data or neural weights. Tests use synthetic fixtures and check causality/numerics. The paper script verifies `evidence/manifest.json`, reads the bundled measured summaries and rebuilds the figure and editable tables. It does not refit models or regenerate the underlying forecast records. Compile `paper/main.tex` and `paper/supplement.tex` with pdfLaTeX twice each.

## 2. Fresh original benchmark (requires public inputs and local model)

```sh
python -m pip install -r requirements-forecast.txt
python scripts/run_local_benchmark.py --download --smoke
# A full original benchmark in a fresh working checkout:
python scripts/run_local_benchmark.py --download
python scripts/analyze_proposal_run.py
```

The wrapper runs acquisition, Swiss preparation, CDC/San José inference, validation selection and the original proposal evaluation. Smoke uses one site/phase and zero lag; full runs use the configured dataset/scenario/lag matrix. `analyze_proposal_run.py` defaults to the full `results/proposal_run` output, not the smoke output. CPU inference uses four threads. The downloader caps model size and requires at least 3 GiB free; allow additional space for environments/data/caches. No GPU or paid compute is required.

The wrapper was checked for its argument/dependency behavior but the entire download/inference workflow was not rerun for this release. Public observations can be revised. A fresh run is therefore a new reproducible experiment under the same rules, not guaranteed bit-identical reconstruction of the historical tables.

## 3. Historical development, confirmation and context replay (archive-dependent)

The original scripts are retained because they encode the tested selection and information boundaries. Their intentional checksum/lock checks are not bypassed by packaging. They expect corresponding raw/processed snapshots, forecast caches, selections and manifests under the original relative locations:

- `run_ideation.py`: screen/revise/refit stages; later stages require recorded revision/method locks.
- `run_ideation_confirmation.py`: explicitly supplied method-lock and refit-selection digests, matching acquired cohort and pinned model.
- `score_ideation_confirmation.py`: locked settings; no new fitting on confirmation outcomes.
- `run_context_sensitivity.py`: all original caches and the Oregon archive; fixed 28/56/112/256-day histories.
- `analyze_context_sensitivity.py`: per-origin context scores; common-date and coverage summaries.

These are **not** one-command fresh-run defaults. `archive/` preserves selected historical metadata for interpretation; it does not contain the raw/cached inputs needed for full replay. Do not copy a lock into a new run and claim the new data were unexamined. Restore matching historical archives to replay, or define a genuinely new experiment and lock before acquiring its outcomes. There is no new holdout created by repackaging the already inspected Oregon sites.

## Tests and environments

`tests/` is the offline suite used by CI. `integration_tests/` contains source-lineage checks that require the original snapshots; run it only after restoring the matching data:

```sh
python -m unittest discover -s integration_tests -v
```

The full original workspace had 89 passing tests. The release excludes two archive-dependent modules from its default test discovery; see `RELEASE_CHECKS.json` for the actually executed release count. The historical lock file lists the original environment; lightweight requirements and pinned forecasting dependencies are separated so paper inspection does not force model installation.

## Results and uncertainty

`evidence/original` contains all original summary rows, including both horizons and reporting lags. `evidence/oregon` contains the later locked-cohort summaries and paired effects. `evidence/context` contains history-length comparisons and coverage. Original error/alert intervals, new-site intervals and the context site-bootstrap have different definitions; consult each table's identifiers and the supplement. No generated figure should be interpreted as additional independent evidence.

The dataset figure is supplied as an archived vector graphic; regenerating it requires the original observations. Dataset statistics and exploratory screen/revise summaries are included under `evidence/datasets` and `evidence/development`.

## Cross-site analysis

`site_results.py` (called by `reproduce_paper.py`) reads `evidence/context/per_site.csv`, selects original-cohort, 256-day, all-available results, and includes every site with an evaluable metric. It produces the main all-site table, a weekly site-level error plot and native/weekly/outage supplement tables. `site_comparison_derived.csv` records site counts separately for errors, sensitivity and false-positive rates. All 54 aggregates were checked against the archived summaries. Later-method alarm thresholds differ from the original common-threshold benchmark; neither comparison represents matched false-alarm burden. No new inference was run.
