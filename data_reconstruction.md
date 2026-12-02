
# Research Direction: From Forecasting to Data Reconstruction

## 1. Problem Description

请基于当前项目已有的代码、数据和实验结果，重新聚焦于 **Time Series Data Reconstruction**，暂时不考虑重建后的下游预测性能。

我们的核心研究问题是：

**How can we leverage pretrained time-series forecasting models to accurately reconstruct missing observations by conditioning on available observations?**

传统 forecasting model 建模的是：

\[
p(X_{\mathrm{future}}\mid X_{\mathrm{past}})
\]

而 reconstruction 需要建模的是：

\[
p(X_{\mathrm{missing}}\mid X_{\mathrm{observed}})
\]

特别是对于内部缺口，模型需要同时利用左右两侧的观测信息。

此前的双向 Chronos 只是从两个方向独立预测，再进行融合，并没有充分利用观测之间的联合约束。我们希望探索更有效的方式，将预训练模型的预测能力转化为重建能力。

## 2. Potential Methods

以下是几个候选方向，不局限于这些方法。

### A. Training-Free Observation-Constrained Reconstruction

冻结 forecasting model，在推理阶段利用已有观测约束和修正模型生成的结果。

可以探索：

- Boundary Correction：利用已知观测与预测结果之间的残差修正缺失区间。
- Posterior Conditioning：生成多条候选轨迹，根据其与已知观测的一致性或条件似然进行筛选或加权。
- Iterative Reconstruction：通过多轮预测与修正，使重建结果更加符合双侧观测。

### B. Observation-Conditioned Fine-Tuning

通过 self-supervised masking 构造训练数据，让预训练 forecasting model 直接学习如何利用双侧观测重建缺失值。

可以探索：

- 利用 Chronos-2 的 covariate conditioning 机制输入右侧观测和 missing mask；
- 使用 LoRA 或 full fine-tuning；
- 冻结 forecasting backbone，只训练轻量的 reconstruction adapter。

训练目标直接使用被遮挡观测上的 reconstruction loss，而不是下游 forecasting loss。

不需要预先决定使用 training-free 还是 fine-tuning。优先寻找简单、有效且具有创新性的解决方案。

## 3. Experimental Plan

### Stage 1: Establish Reconstruction Benchmarks

复用已有 Tycho 和 CDC wastewater 数据，建立独立的数据重建评价框架。

构造不同缺失条件：

- 不同 missing rates；
- Random missingness；
- Regular subsampling；
- Block missingness；
- 不同缺口长度和位置。

只在被人工遮挡的真实观测上评价重建准确率。

Baselines 包括：

- Linear Interpolation；
- Spline / PCHIP Interpolation；
- Kalman Smoother；
- Forward Chronos；
- Bidirectional Chronos；
- MOMENT、TabPFN-TS 等已有 reconstruction foundation models。

### Stage 2: Explore Training-Free Methods

首先探索如何利用已有观测约束 forecasting model 的生成结果。

重点分析：

- 为什么现有双向 Chronos 不一定优于线性插值？
- 预训练模型是否能够提供传统插值无法恢复的动态信息？
- 更有效的 observation conditioning 是否能够改善重建准确率？
- 哪些缺失条件最能体现 forecasting model 的优势？

### Stage 3: Explore Fine-Tuning

如果 training-free 方法存在明显局限，或者实验表明模型具有进一步提升的潜力，则探索 observation-conditioned fine-tuning。

比较：

- Zero-shot reconstruction；
- Training-free observation conditioning；
- Reconstruction adapter；
- LoRA fine-tuning。

重点验证 fine-tuning 是否能够改善不同缺失条件、未见时间段和未见监测序列上的重建能力。

### Stage 4: Evaluation and Analysis

主要评价指标：

- Reconstruction MAE；
- Reconstruction RMSE；
- Peak magnitude error；
- Peak timing error；
- Trend recovery accuracy。

严格划分训练、验证和测试数据，避免重叠窗口、归一化和模型选择造成数据泄漏。原本未采样的位置不能作为真实评价目标。

## 4. Research Instructions

请先调研相关工作，明确现有 forecasting foundation models 在 reconstruction 方面已经做了什么，以及上述候选方法与现有工作的区别。

充分复用现有代码和实验结果，不要重复无必要的实验。先进行小规模实验，再根据实际发现决定后续方法。

不要为了创新而增加不必要的方法复杂度，也不要预设 foundation model 一定优于传统插值。

最终目标是找到一种具有明确研究动机、方法创新和稳定重建性能的解决方案，并总结关键实验发现、失败尝试和后续研究方向。
