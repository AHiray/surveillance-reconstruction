# Course report and presentation

[Five-page report](report.pdf) · [Eight-slide presentation](presentation.pdf) · [Experiment record and reproduction commands](../../experiments/final_study/README.md)

Compile from this directory using pdfLaTeX. The figures and table inputs are included. The same source package works on Overleaf with report.tex or presentation.tex selected as the main file.

```bash
pdflatex -halt-on-error report.tex
pdflatex -halt-on-error report.tex
pdflatex -halt-on-error presentation.tex
pdflatex -halt-on-error presentation.tex
```

## 汇报提示

第 1–2 页从一段真实的麻疹报告缺口讲起。遮掉原本有记录的周，才能验证中间重建得怎样。展示两侧观测如何约束预测，并把示例与跨州平均结果区分开。

第 3–4 页解释联合残差估计。相邻报告的预测误差可能高度相关，多个相似的误差只提供有限的新信息。先讲相对旧版修正的改善，再给出同表的 Kalman 结果和两个留出期。

第 5–6 页区分整体水平、斜率和弯曲形状。82% 是一个时期里相对 Kalman 的平方误差收益分解。远期历史在另外两个时期也改善水平估计，但季节信息的消融结果随时期改变。

第 7–8 页用 CDC 回答单独的应用问题。同一个下游预测器在原始稀疏历史上取得最低 MAE。最后明确保留联合估计作为 Chronos 候选方法，并结束本轮方法探索。
