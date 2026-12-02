# Evidence map for the final report

Retain Observation-Constrained Bidirectional Forecasting with Joint Residual Estimation as the candidate. Model development is closed. Each row below addresses a distinct question or test panel.

| Stage | Evidence and scope |
|---|---|
| Motivation | [Original FGR paper](../../paper/main.pdf), [fixed route comparison](../routes/final/evaluation/TABLE.md), [verified-feedback routing](../utility/REPORT.md) and [true-value restoration](../restoration/REPORT.md). Forecast accuracy, historical imputation accuracy and alert quality can diverge. These forecasting metrics do not enter the Tycho reconstruction rankings. |
| RQ1 | [Forward, reverse, endpoint, MOMENT and LoRA](../reconstruction/REPORT.md). Bidirectionality and endpoint correction can improve historical reconstruction. Edge gaps have only one conditioning side. The earlier 87.33 vs 87.53 comparison is downstream GRU validation MAE, not imputation MAE. |
| RQ2 | [Multi-observation and matched adapter ablations](../conditioning/REPORT.md). Additional anchors help in some periods; averaging more anchors can dilute the nearest endpoint. The cross-direction hidden-state adapter did not consistently outperform a capacity-matched self adapter. |
| RQ2 | [Joint projection and independent state/time panels](../residual_process/REPORT.md). The strongest test of the retained candidate uses both new states and new dates. The primary endpoint was an internal gap of at least eight weeks. Include both external periods and the statistical smoother. |
| RQ3 | [Oracle, matched shape heads, semi-synthetic templates](../dynamic_information/REPORT.md). Gap level, slope and orthogonal curvature can be assessed separately. Measles temporal replication and animal rabies disease/time transfer are different generalization tests. |
| RQ3 | [Calendar context length and peer observations](../information/REPORT.md), [controlled history ablations](../global_local/REPORT.md). Most of the MSE gain from extending history occurs in the level; the type of history needed varies. No global–local model passed the development gate. |
| Application | [CDC protocol](CDC_DESIGN.md). Distinct fixed-forecaster test; no feedback into candidate design. |
