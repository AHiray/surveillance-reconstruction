# Reconstruction-aware forecasting

[研究报告](REPORT.md) · [研究方案](design.json) · [完整程序入口与进度](../../docs/RESEARCH_PROGRESS.md)

从仓库根目录运行。依赖使用原 GRU 环境，另需 scikit-learn 1.4.2（本次运行版本）。无需网络或 Chronos 权重。输入是原 Tycho CSV、已冻结的 CDC 清洗快照以及归档逐起点预测。命令中的 replay 目录必须为空；程序拒绝覆盖已有实验输出。图形入口 figure.py 读取随附结果。

```sh
export PYTHONPATH="$PWD/src"
export OPENBLAS_NUM_THREADS=1
u=experiments/utility
r=replay_utility
python "$u/test_study.py"
python "$u/oracle.py" "$r/archive_oracle"
python "$u/factors.py" "$r/factors" --archive-dir "$r/archive_oracle"
python "$u/panel.py" "$r/smoke" tycho --smoke
python "$u/route_selection.py" "$r/smoke" "$r/smoke_selector"
for d in tycho cdc_matched; do
  python "$u/panel.py" "$r/panels/$d" "$d"
  python "$u/controlled.py" "$r/panels/$d" "$r/contrasts/$d"
  python "$u/route_selection.py" "$r/panels/$d" "$r/selection/$d"
done
python "$u/audit.py" "$r" "$r/audit"
```

## 文件与统计口径

- `archive_oracle/` 为原实验三种稀疏条件的逐窗口 Δ 和按条件、时期、种子的 MAE、RMSE、赢率及 Δ 分位数。Equal 是先在预测尺度取均值，Oracle 用一个窗口的整段未来 MAE 决定路线。
- `factors/associations.csv` 为同序列同条件内的秩相关；仅含发报时可见特征。公式在 `features.py`。缺少足够报告估计变化、粗糙度或相关时使用零。信号“增长率”是变换后数值每步的最近变化；相邻报告相关没有假设等间距。
- `panels/{domain}/{seed}.csv.gz` 每行对应一个条件、遮挡重复、序列、起点及模型种子，保存掩码、特征、各路线误差、选择标签、告警和历史反馈。rep 是局部重复编号；规则使用两个唯一相位，近/远/快/慢干预均为确定性。变化速率是相邻原始报告间绝对变换值差除以相隔步数，将该速率赋给右端报告（第一个报告沿用首个速率）。fast/calm 选择平均速率最高/最低的一组连续被删报告。posthoc 前缀字段与 fast/calm 干预都排除于部署选择器的训练和主要评估。
- `selection/{domain}/metrics.csv` 给出每个时期、条件、种子与方法的误差、上涨指标、收益及 Oracle 兑现比例。primary 行只包含规则/随机/连续。等权集成不选单一路线，因此 choose_B 无定义。加权标签可用率是 label 列。`predicted_delta.csv.gz` 保存所有选择器的窗口级 Δ 预测、实际 Δ 和可核验反馈数。
- `audit/*_oracle.csv` 覆盖扩展面板所有条件，包括诊断掩码；Δ 分位数是按种子、条件内窗口/遮挡实例的经验分位数，赢率使用序列等权。其他文件记录跨种子赢家一致性与归档复用检查。`contrasts/` 保存快慢分层及时间构成分解。
- 所有选择器超参数固定。主训练集对每个序列、每个条件等权，所有种子分别拟合。等量消融只改变训练窗口抽取；整数配对需要删去各序列可能存在的最后一个奇数余项。小样本消融不能视为经过独立筛选的新最佳模型。
