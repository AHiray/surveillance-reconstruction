# 研究进度

| 阶段 | 已完成的工作 | 可接续的产物 |
|---|---|---|
| 稀疏输入路线比较 | 固定 A 为线性插值 + Grid-GRU、B 为时间感知 GRU；相同保留数下逐窗口比较 | [最终配对表](../experiments/routes/final/evaluation/TABLE.md) |
| 补全器改进 | 同一预测器下，双向回填改善单向版本，验证期未稳定胜过线性插值 | [内部缺口实验](../experiments/routes/interior/README.md) |
| 补全何时有用 | 已完成逐窗口 Oracle、特征关联、同窗口多遮挡干预、历史反馈与岭回归选择器、等量配对训练消融及上涨指标 | [研究报告](../experiments/utility/REPORT.md) · [复现与数据字典](../experiments/utility/README.md) |

本阶段首次使用 Tycho 1958–1959 年作为后续时间评估；该时期已经查看。CDC 2026 年的结果属于现有站点上的回顾性分析。本阶段已有三种子逐窗口误差和掩码，可直接复用。实际选择器未稳定优于固定路线或等权集成。后续若研究预测分歧和保守选路，应使用新的未查看时间段或队列，并在评分前锁定规则。

## Tycho 历史真值恢复诊断

已完成不补、线性插值和人工遮挡真值补回的同窗口配对实验。固定权重下，缺口后有 18 周报告时真值几乎不改变预测；尾部真值比末值持平更有用。分别训练后，较早缺口的差值也发生变化。Tycho 1960–1961 年已用于本次时间留出；后续不能再将其标作未查看时期。[实验报告与复现](../experiments/restoration/REPORT.md)

## 独立重建基准

已在相同人工遮挡点上比较线性、PCHIP、Kalman、冻结 Chronos、MOMENT、输出适配器及两种训练种子的 LoRA，并在配对子集完成时间索引 TabPFN。Tycho 较长内部缺口受益于双向端点修正，CDC 总体 MAE 仍支持局部水平平滑。Tycho 1962–1963 年以及本轮留出序列的结果现已查看；后续验证应另选队列或时期。下一步优先在新序列上预先分开内部和边缘缺口，检验长内部缺口的改善是否复现。[研究报告](../experiments/reconstruction/REPORT.md) · [复现与数据字典](../experiments/reconstruction/README.md)

## 多观测约束与跨序列复核

已在 Tycho 15 个新增州的两个时期及 CDC 18 个新增流上检验多点残差、三/六系数校准、同容量双侧/本侧隐藏表示适配器（两个种子）及内部专用 LoRA 开关。Tycho 两期内部 MAE 相对端点分别降低 1.74 和 1.66 例；CDC 2024 年改善，后期仍有合格内部缺口的三站均退步。原州及新增州的 Tycho 1964–65，以及新增 CDC 站点的 2024–26 重建结果，均已查看。下一步应在不同的保留时期检查额外残差信号是否发生漂移。[实验报告](../experiments/conditioning/REPORT.md) · [逐序列配对汇总](../experiments/conditioning/panel/paired.csv) · [复现](../experiments/conditioning/README.md)

## Tycho 残差过程重建

已从旧训练窗估计 Chronos 标准化预测误差的周距相关结构，以多个已知报告联合估计缺口残差。新评估排除以往 24 个辖区，1966–67 和 1968–69 分别有 24 和 19 条合格序列。冻结联合条件法在两个时期的长缺口 MAE 均优于旧自适应修正，仍落后于 Kalman；LoRA 中位预测与残差过程组合没有稳定优于冻结版本。两个时期均已查看。保留 CDC 已有结果，后续优先在新密集数据中验证病例量级、观测噪声与实际可恢复动态的关系。[研究报告](../experiments/residual_process/REPORT.md) · [逐点结果与复现入口](../experiments/residual_process/README.md)

## 统计平滑以外的时间动态

已完成 Tycho 麻疹和新增动物狂犬病时间留出、逐缺口 Oracle、同容量形状残差头、水平/斜率/曲率分解，以及已知潜在轨迹的配对模拟。麻疹 1972–73 长缺口的 Chronos 联合估计优于 Kalman 1.28 例 MAE，平方误差改善约 82% 来自缺口水平；非线性曲率收益与可见不确定性指标没有稳定复现。当前不推进新路由器，后续优先使用独立观测验证曲线形状。麻疹与动物狂犬病的 1970–73 年面板均已查看。[研究报告](../experiments/dynamic_information/REPORT.md) · [逐缺口误差](../experiments/dynamic_information/panel/long_gap_errors.csv.gz) · [复现命令](../experiments/dynamic_information/README.md)

## 可用观测信息：远期历史与跨州同期报告

在固定目标、近端 26 周和右侧 8 周的 Tycho 配对实验中，156 周相对 26 周的 Chronos MAE 在 1974–75、1976–77 分别减少 3.10 和 2.63 例；约四分之三的 MSE 降幅来自缺口水平。额外历史在同起点交叉遮挡的 8 月子集上尤其有用，但远处周序、相对季节性统计模型的优势和跨州同期指标的增益均未稳定复现。本轮未微调，1974–77 年已查看，1978 年以后未用于本阶段评分。[报告](../experiments/information/REPORT.md) · [逐点结果](../experiments/information/evaluation/points.csv.gz)

## 远期历史的信息消融（主要方法探索收束）

已在固定近期 26 周与右侧 8 周的条件下比较远期 78 周的原序、随机置乱、反序、分块置乱、均值、季节均值和季节箱内置乱。开发期保留季节位置有用，但原序、季节和模型相对统计基线的优势未在 1979–81、1982–84 两期稳定复现。后期只有 3 州、12 个合格窗。输出误差的改善仍集中于缺口水平，不能据此推导只需全局均值。预定 Global–Local 启动条件未满足，结束主要方法探索。1985 年以后未用于本轮评分。[研究报告](../experiments/global_local/REPORT.md) · [逐点消融结果](../experiments/global_local/evaluation/points.csv.gz)

## 最终报告与 CDC 独立站点应用

主要方法探索已结束。保留双向 Chronos 加观测约束与联合残差估计作为候选方法。对 Tycho 两个独立州与年份留出期的长内部缺口，联合估计比自适应多观测修正低 0.44 和 0.27 例 MAE，但两期 Kalman 都更准。1972–73 年联合估计相对 Kalman 的平方误差改善中，82% 来自缺口平均水平，3% 来自曲率。远期历史消融未支持另建 Global–Local 模型。

单独锁定 12 个此前未用的 CDC 站点。在 381 个预测起点、1,746 个未来实测目标上，所有方法覆盖率均为 100%。同一个 14 天 Chronos 预测器的 MAE 为原始稀疏历史 0.3533、联合重建 0.3771、线性插值 0.3979。此次验证按站点独立，使用当前快照回顾评分，8 个站点来自 Illinois。结果未用于调整重建方法。[最终报告](../paper/final_study/report.pdf) · [演示稿](../paper/final_study/presentation.pdf) · [复现入口](../experiments/final_study/README.md)

## 最终报告重组：主实验与消融

Tycho 主表固定六个外部基线和最终方法，同时报告全部缺口和至少八周的内部缺口。原定两个州与年份留出期均保留，本次属于已查看面板上的基线补全。新增均值、GP 和同窗 MOMENT 结果。1966–67 年全部缺口上最终方法 MAE / RMSE 为 13.76 / 24.72，1968–69 年 Kalman 最低（5.50 / 9.22）。两期长内部缺口也是 Kalman 最低。四步 Chronos 消融中双向预测在两个时期均改善单向预测，联合估计相对普通双向预测的长缺口 MAE 改善为 0.23 和不足 0.01 例。[配对实验、评分文件与复现命令](../experiments/final_study/benchmark/README.md)
