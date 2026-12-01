# 锁定后的最终评估

[配对主表](evaluation/TABLE.md) · [机器可读表](evaluation/main.csv) · [评估前的方法与时间段锁定记录](lock.json)

在仓库根目录、原实验的 Python 环境下复现：

```sh
PYTHONPATH=src python experiments/routes/final/evaluate.py replay_routes/final
```

输出目录必须是新目录。已有验证、旧测试的结果直接从原逐起点记录读取。Tycho 的新时期沿用原八州、26 周历史、1 周预测、每四周一个起点；用原训练程序和三个既定种子恢复 A、B，逐一对照归档验证误差，然后对 1956–1957 年评分。CDC 使用已有等数量协议（56 日历史、未来 14 日内真实目标）。每个起点先确定目标，再对三种输入条件各保留 ceil(N/2) 个报告；A、B 和 Kalman 共享每一个已遮挡的历史。锁定后没有增加候选或调整超参数。

[evaluation/paired_origins.csv.gz](evaluation/paired_origins.csv.gz) 保存每个种子的掩码、未来真实目标、保留数与配对误差。[evaluation/new_tycho_predictions.csv.gz](evaluation/new_tycho_predictions.csv.gz) 另存新时期的 A、B 预测值。[evaluation/by_seed.csv](evaluation/by_seed.csv) 和 [evaluation/paired_series.csv](evaluation/paired_series.csv) 可用于核对跨种子、跨序列的方向一致性。所有数据角色按这次比较前的使用历史标记；新时期仍属于同一历史快照中的时间留出。
