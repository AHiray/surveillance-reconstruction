# 稀疏监测序列的两条预测路线

[逐条件路线主表](comparison/TABLE.md)并列给出六个关键方法、Kalman、Equal-four 和 FGR。主表包含原实验的验证和测试结果、覆盖率及配对差值。[完整 CSV](comparison/main.csv)另含每个方法相对原始采样的 MAE 变化。[逐序列配对差值](comparison/paired_series.csv)可定位哪些州或站点影响了均值。所有差值都是在相同起点、目标、历史长度、掩码和数据源内计算。两类数据分别训练、分别报告。

## 选择路线 A

| 验证协议，三个训练种子和各条件等权 | 插值 + Grid-GRU | 直接无时间 GRU | 直接时间 GRU |
|---|---:|---:|---:|
| Tycho，病例数 | 87.33 | 89.69 | 89.21 |
| CDC 原始协议，对数浓度 | 0.4733 | 0.4731 | 0.4862 |
| CDC 等数量，探索性，对数浓度 | 0.4805 | 0.4911 | 0.4902 |

- **冻结同一个下游模型。** Tycho 验证集三种稀疏条件下，线性插值都改善了 Raw Chronos 的 MAE；单向回填在连续缺口下比 Raw 更差。CDC 原始协议中，线性插值在三个条件下都比 Raw 更差；单向回填仅在周采样下略优于 Raw。此前插值可以看到内部缺口的两个端点，单向模型只能看到左侧。该比较无法回答双向回填的问题。
- **固定可训练骨干。** 三个 GRU 使用同一个 GRU 和预测头、同一归一化、训练样本、掩码、优化器和 epoch 选择。Grid 输入插值和真实观测掩码。时间 GRU 的真实观测、相邻间隔、末次观测年龄以及已知窗口长度能重建整个采样日程。两个表示的有效循环步数不同；它们的差值包含表示和处理插入步的联合影响。时间和无时间 GRU 之间的消融则直接估计添加两个时间特征的净效应。冻结 Chronos 与拟合 GRU 的差值只用于比较实际方案。
- **缺口形态。** Tycho 验证集从原始变为随机缺失时，Grid、无时间、时间 GRU 分别退步 20.34、18.49、20.68 例；连续缺口下分别退步 25.48、25.34、26.26 例。Grid 的总体优势来自较低的误差水平，未表现出对所有遮挡更小的退步。规则降采样时直接模型略优。CDC 等数量探索实验从原始到连续缺口的退步分别是 0.037、0.048、0.043。CDC 原始协议两个最强方案的均值只差 0.0002。三个种子改变初始化和训练顺序，使用同一套掩码；站点数和种子数限制了外推。[逐种子结果](controls/scores.csv)
- **已有与新增对照。** 原有 Grid 和时间 GRU 已提供同骨干对照。过去缺少的是同一个受训预测器、同样能使用缺口两侧观测时对补全器的直接比较。新增的[内部缺口实验](interior/)固定 Grid 和末值尾部，分别训练线性、单向和双向输入版本。

## 已完成的尾部实验

[实现前固定的设计](design.json)只替换 Grid-GRU 中末值持平的尾部填充。最近三次真实观测的成对斜率中位数给出趋势，外推随缺口长度衰减，并受近期观测范围约束。相同模型使用原特征即为消融。提出这一设计的依据是 Tycho 验证集年龄至少 8 周的 15 个窗口中，Grid 的 MAE 为 390 例，无时间 GRU 为 357 例。该小亚组只提供诊断线索。[年龄分层](comparison/validation_age.csv)

| 最终留出，各条件等权 | 序列 / 起点 | 原版 | 趋势尾部 | 三个种子的配对差值（新 − 原） |
|---|---:|---:|---:|---|
| Tycho 同州新时期，1954–1955 年 | 8 / 206 | 145.937 | 146.671 | +1.958、+0.126、+0.117 |
| CDC 新站点，原始协议 | 3 / 59 | 0.4365 | 0.4337 | −0.00463、−0.00395、+0.00030 |

训练与选 epoch 仍只使用原训练段和原验证段。Tycho 延长了原日期网格，跨留出边界的目标排除；CDC 按原训练期元数据排除了原有 30 个站点及此前评估过的 10 个 Oregon 站点，纳入其余 18 个合格站点，不按测试支持补选。其中只有 3 个 Oregon 站点有合格起点。每个条件的两种方法都覆盖了全部起点。源数据均为回顾性快照。原有测试以及 CDC 等数量分析继续标为探索性。

按预先约定的同一数据源三个种子全部改善的标准，趋势尾部没有通过。保留末值尾部。逐种子结果、逐站点配对和逐起点预测见 [Tycho](tycho_tail/) 和 [CDC](cdc_tail/)。完整独立复跑的 33,330 条验证、旧测试和新留出预测记录逐字段一致。[复跑核对](tail_replay.json)

## 复现

从仓库根目录运行，使用 [原实验锁定的环境](../irregular/requirements.txt)。下面的输出目录必须是新目录。新增代码复用已有数据筛选、模型训练和预测入口。FGR 与旧报告保持原样。

```sh
export PYTHONPATH="$PWD/src"
python experiments/routes/compare_routes.py replay_routes/comparison
python experiments/routes/render_table.py replay_routes/comparison
python experiments/routes/controls.py replay_routes/controls
python experiments/routes/diagnose.py replay_routes/validation_scale.csv
python experiments/routes/tail.py replay_routes/tail --new-sites experiments/routes/new_sites
python experiments/routes/test_tail.py
python experiments/routes/interior/test_interior.py
python experiments/routes/interior/run.py replay_routes/interior
```

CDC 新站点可从随附的已清洗快照直接复跑；重新下载时可用 `python experiments/routes/new_sites.py replay_routes/new_sites`。重新选站需要原始采集留下的训练期站点元数据。采集程序保存站点名单、逐请求 URL 和哈希、清洗审计以及压缩快照校验和。公开数据更新可能导致新下载结果与已冻结快照不同。
