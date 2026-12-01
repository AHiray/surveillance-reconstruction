# Sparse surveillance experiment

The two measured runs compare ten methods on fixed retrospective forecast panels. The analysis in [results](results) uses common test origins across **all** methods and conditions within each source. Each source has its own GRU fits, target units and evaluation. See [the one-page findings](results/findings.pdf) and [the equal-count main figure](matched_results/main.png).

## Reproduction

Run from the repository root. Use Python 3.12 and a fresh environment. Commands below use new output directories. The runner rejects an existing destination.

```sh
python -m venv .venv-irregular
. .venv-irregular/bin/activate
python -m pip install -r experiments/irregular/requirements.txt
export PYTHONPATH="$PWD/src"
python scripts/acquire_model.py
python -m unittest discover -s tests -v
python experiments/irregular/test_backfill.py
python experiments/irregular/run.py tycho replay/smoke --smoke
python experiments/irregular/run.py tycho replay/tycho --verify-lock experiments/irregular/runs/tycho/lock.json
python experiments/irregular/run.py cdc replay/cdc --verify-lock experiments/irregular/runs/cdc/lock.json
python experiments/irregular/compare.py replay replay/analysis
```

Place the supplied Project Tycho v1.1.0 CSV in `ProjectTycho_Level2_v1.1.0/` at repository root. Attribution: Project Tycho, University of Pittsburgh; van Panhuis et al., *Contagious Diseases in the United States from 1888 to the Present*, NEJM (2013). [Level 2 record](https://zenodo.org/records/12608994).

The CDC replay reads the compressed processed snapshot bundled under `inputs/`. Its decompressed SHA-256 matches the acquisition manifest. The original `scripts/acquire_cdc.py` produced it with its default 30-site selection and QA rules. The fetched snapshot had 11,108 cleaned site-days before analysis-window filtering. Per-request UTC timestamps and raw hashes are in `runs/cdc/cdc_acquisition.json`; its legacy top-level retrieved_date is hardcoded in the upstream script. The dataset update was 2026-11-30 UTC. Collection dates and Tycho week-end dates stand in for availability (zero assumed lag). Historical release vintages are unavailable. [CDC data](https://data.cdc.gov/d/j9g8-acpt).

## Cohorts and masks

- **Tycho.** US, STATE, MEASLES, CASES, nonnegative integer counts, seven inclusive days ending Saturday. Collapse identical state-week counts and exclude conflicting counts. Retain reported zeros. Missing weeks remain missing. The study spans 1940–53. Rank states by observed 1940–49 training weeks with at least 80% full-period coverage; break ties by state abbreviation and take eight. Validate in 1950–51, test in 1952–53. Each example uses 26 weeks to predict one week. Origins are four weeks apart. Each of the three sparse histories retains ceil(N/2) of its N observed weeks. Regular alternates by observed rank and origin phase (wrap for odd N). Random chooses without replacement. Block drops consecutive observed ranks at a random feasible start. Masks are deterministic by state and origin, shared across methods. They describe window-level interventions; FGR historical replay always uses the *current* window's retained subset.
- **CDC.** Use the original chronological cutoffs, native, weekly and 21-of-84-day outage masks (seed 0), and original concentration transform. The new CPU protocol uses 56 input days, 28-day origin spacing, and forecasts all 14 following days. Fit separately from Tycho. The new cohort, history and origin panel differ from the milestone. The old scores remain historical context. Here weekly and outage schedules approximate real sampling interventions and have different counts. Calendar coverage divides reported site-days by the full split grid for **all** selected sites, including inactive periods.
- **Eligibility.** Choose origins on the native grid before masking. Require three native historical reports, one exact target, and the entire forecast horizon inside the same split as issuance. Never force a retained endpoint. Score each origin over its available exact future dates. A masked history with no report has a failed forecast row. Real targets stay fixed even when an input report is removed. Native gaps and CDC censored values never serve as imputation truth.

## Models and evaluation

Persistence and the project's local-level Kalman use the visible prefix (fixed q/r = 1/7 per grid unit). All neural point forecasts are clipped at zero on the modeling scale. Chronos uses the frozen Bolt Small median at the project-pinned revision, batched on CPU. Raw leaves holes. Simple linearly interpolates the interior and carries the last value through the tail. For each historical gap, backfill issues one forward forecast from the **original masked prefix** ending before that gap. With only one prior report it carries that report. Both fillers leave unsupported leading positions missing. Each filled history then goes through the same future forecaster. A simple interpolant can use a right endpoint already known at issuance. Backfill has only the left prefix. Their gap scores measure these implemented use cases.

Equal-four and FGR reuse the repository's four reconstructions and mature-feedback weights. Each window replays historical origins on its visible prefix over up to 12 weeks at weekly spacing, with at least three retained inputs per backtest. Only retained exact feedback enters FGR. The fixed eta is 4, loss scale is one target unit, and fewer than three scored backtests gives equal weights. These choices make this a new protocol rather than a numerical reproduction of the old tuned benchmark.

The three GRUs share one model per source and architecture across all selected streams. All use hidden size 16, Adam, the same masked training panels, normalized absolute error on exact targets, 12 epochs, seed 8803 and validation-only epoch selection. Each window's scale uses only retained values (mean absolute value, floor 0.1). Heads directly output each lead. Grid uses simple-fill values and a mask (leading missing values encoded as zero). Time-GRU encodes only the retained sequence, with log(1 + elapsed grid steps) and log(1 + age) at the head. The first interval is zero. No-time uses the identical network with both time inputs zeroed. Padded positions follow real observations; the head reads the last real hidden state. Training losses average observed labels per batch. Validation selects by mean of site-level origin MAEs across conditions before output clipping.

Test MAE averages within origin, then within series, then equally across series in each condition. Case counts remain in cases, so absolute effects are sensitive to high-count states. Paired differences use the same origins. Imputation MAE pools scored artificial gaps within each series before equal-series averaging; a position appearing in overlapping windows is a separate forecast task. Forecast and imputation MAE have different denominators. A single split, initialization and schedule per random/block condition limit inference about ranking stability.

CDC rise truth uses a >25% increase in median exact concentration in the final seven days over the trailing 14-day retained exact baseline. Predictions use all seven final calendar days. Sensitivity and FPR are site macro averages over sites with relevant labels. For calibrated alarms the smallest observed negative validation score satisfying the 10% site-macro FPR budget supplies a threshold per method/condition; test uses strict exceedance. Common 1.25 thresholds are also reported. Missing baselines or endpoints preclude an alarm evaluation. No Tycho event definition or clinical outcome was fitted.

## Output map

| Deliverable | File |
|---|---|
| Pre-fit series list, input digest, seed, environment and study configuration | `runs/{tycho,cdc}/lock.json`, `config.json` |
| Model version, weight digests and source manifests | `runs/{tycho,cdc}/model.json`, `runs/cdc/cdc_*json` |
| Split-level audit, zero/censor counts and eligible origins | `results/data_audit.csv`; individual series in each run's `audit.csv` |
| Validation and test origin × condition × method predictions | `runs/{tycho,cdc}/origins.csv.gz` |
| Shared-origin MAE and deterioration from native (positive = worse) | `results/common_mae.csv` |
| Individual series paired MAE (method minus reference) | `results/paired_common.csv` |
| Available-case scores, forecast coverage and pair counts | Each run's `series.csv`, `summary.csv`, `paired.csv` |
| Matched-gap MAE, scored / hidden positions, backfill support | `results/imputation.csv`; fallback_steps / filled_steps describe single-report carry-forward among all filled positions |
| Mean retention, age and longest gap in weeks or days | `results/gap_geometry.csv` |
| CDC alert thresholds, sensitivity, FPR and positive/negative counts | `runs/cdc/alerts.csv` |
| Training/inference wall seconds, parameter counts, batched calls and number of contexts | Each run's `cost.csv` |

Origin files store the full forecast vector, future target vector (null = unscored), retained mask, hidden-position count and imputation error sum. Mask bits run oldest to newest. Training origins are counted in the audit. Timing covers validation + test inference; Chronos stage times measure prediction calls and exclude loading, Python context construction and file I/O. The four-candidate stage shares one inference bank between Equal-four and FGR. Backfill total adds gap inference to its future inference. Observed timings depend on hardware and concurrent load.

### Matched-count CDC follow-up

After the core analysis, we applied the Tycho masking protocol to the same CDC native origins and exact targets. Each GRU was refit with these four conditions, on the original CDC splits and training budget. Compare all four conditions *within this refit*. This exploratory check uses the same sites and outcomes already examined. Its per-origin outputs and costs are in `runs/cdc_matched/`; the equal-count comparison of both domains is in `matched_results/`.

```sh
python experiments/irregular/run.py cdc replay/cdc_matched --matched-cdc --verify-lock experiments/irregular/runs/cdc_matched/lock.json
python experiments/irregular/compare.py replay replay/matched_analysis --matched-cdc
```
