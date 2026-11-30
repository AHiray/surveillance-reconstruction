# Methods of interest

The main comparison asks whether representations of past missing data help a frozen model, and whether recent error feedback adds value.

| Name in paper | Result identifier | Mechanism | Main implementation |
|---|---|---|---|
| Raw Chronos | `missing` (original), `chronos_missing` (later) | Daily log-target grid, missing dates remain NaN | `forecasting.py`, `core.reconstruction` |
| Equal four | `equal4` | Average forecasts from four reconstructions | `run_proposal.py`, `run_ideation.predict` |
| FGR | `fgr` (original), `fgr4` (later) | Exponentially weight reconstruction forecasts by mature past error | `core.feedback_weights`, `ideation.blend_weights` |
| Local-level Kalman | `kalman_level` / `kalman` | Latent random-walk level with noisy observations | `core.forecast_local_level_kalman` |
| Flow-informed reconstruction | `flow_linear`, `fgr_flow5` | Add reconstruction informed by paired past relative flow | `flow.py`, `run_proposal.py` |
| Utility-selected blend | `utility_diverse` | Fixed Kalman–Chronos mixture selected for earlier rise sensitivity under a fitting FPR budget | `run_ideation.py` |
| Shrinkage blend | `shrunk_unique` | Adaptive mixture pulled toward a fixed prior when feedback is weak/stale | `ideation.py`, `run_ideation.predict` |

Four reconstruction candidates: carry-forward, linear interpolation, smoothed interpolation and damped local trend. They preserve observed values and cannot use endpoints unavailable at issuance. The model is Chronos-Bolt Small, revision `772f3d25d38aec6d914c8949dab4462e2d46f5d8`, frozen throughout. The blend operates on transformed-target forecasts.

The original and later FGR result identifiers refer to related implementations with different selection stages; do not merge their results without accounting for parameters and thresholds. Original direction-loss FGR, fixed/select-best candidates, persistence, robust medians/trends and bias correction are retained as controls/ablations. Screening a method does not mean the final paper endorses it.

## Causal information boundary

A report must be retained by the permanent mask and released under the assumed lag. Removed reports never return to feedback. Historical forecast horizons must be fully mature; only retained uncensored target dates score adaptive feedback. The evaluator may score hidden exact observations, but they must not influence predictions. The feedback window (84 days) is separate from input history and from the two-week baseline used to define rises.

## Interpretation of the endpoints

MAE scores observed future target dates on the source's log scale. A rise compares exact measurements in the final forecast week with an available two-week baseline; predictions use all seven calendar days, not future sample dates. The actual event is a greater-than-25% increase. Later methods can have different frozen prediction-ratio thresholds. Compare both common thresholds and calibrated operating points; no clinical outbreak truth or episode-level timeliness is measured.
