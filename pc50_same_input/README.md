# PRBench 602 同输入路由实验

正式模型为 new_50pc。每道题只输入与原 Fused、R-learner 和 DR-learner 相同的 PC1 至 PC50。模型自带的 PB 预测由同一组 PC 和当轮 PB 训练标签拟合。GS 池、PB 池、测试题、训练标签、随机排序及评分规则逐轮配对。

## 模型结构

![50 维 PC 路由模型](../docs/pc50-router.png)

PB 修正项为 a(x) × (预测 PB − GS 训练题的预测 PB 均值)。均值定义了修正的零点，系数随题目特征变化。

## 同输入实验结果

主结果采用每轮仅在训练池拟合 PCA 的 600 轮比较。平均 AUC 使用原始 GL 单位。

| GS 数量 | 原 Fused | R | DR | 新 50 维模型 | 相对原 Fused 差值 |
|---:|---:|---:|---:|---:|---:|
| 50 | 0.3204 | -0.1923 | 0.2832 | 0.3823 | +0.0619 |
| 100 | 0.3552 | -0.0088 | 0.3774 | 0.5780 | +0.2227 |
| 150 | 0.4138 | 0.1594 | 0.3962 | 0.6578 | +0.2440 |

![每轮训练集 PCA 下各方法的收益](clean_rotating/gain_curves.png)

原历史划分使用原归档 PC 时，三档提升 0.0771、0.2210、0.2538。将新旧模型的预测 PB 逐题固定为同一数值，三档仍提高 0.0446、0.1768、0.2205。单独留出的固定 121 题上，三档提高 0.1261、0.0856、0.0471，按题目配对重抽样的三个 95% 区间均覆盖零。

## 方法

对前 8、15、30 和全部 50 个 PC 分别计算 RBF 相似度，再等权平均。第一步用 PB 池上的核岭回归预测 PB。第二步用 GS 标签训练 GL 路由，基础语义相似度之外，模型还学习一项 PB 修正，让相似题共享 PB 系数。GS 只有 50 条时，对上下各 5% 的训练 GL 做半幅缩尾。最终直接按预测 GL 排序。代码见 [router.py](router.py)。

new_50pc 的最后一个核显式使用第 31 至 50 维。leading_pc 是之前仅用前 8、15、30 个 PC 的对照；constant_pb 和 gold_only 分别用于评估题目相关的 PB 系数和 PB 本身的贡献。上述对照在训练和预测入口都接收同一个 50 列矩阵。

## 评价

- [历史划分](historical/summary.csv) 使用既有的 600 组划分和原实验保存的基线预测。该组历史 PCA 由全部 602 道题拟合。
- [逐轮仅训练集拟合 PCA](clean_rotating/summary.csv) 沿用相同的 600 组划分，从已有向量重新拟合每轮 PCA。所有方法都只接收输出的同一组 50 个 PC。每轮 GS 和 PB 标签决定该轮 GL 缩放，原固定系数 Fused、R 和 DR 均重新训练。
- [固定留出](holdout/summary.csv) 在本轮模型开发时留出 121 道题，在其余 481 道题上拟合 PCA，重抽 200 组 GS/PB 训练划分。此前的项目实验已经评估过全部 602 题。固定留出题的配对 bootstrap 区间描述测试题组成带来的波动。

三种评价都用原始 GL，配额从 20% 到 80% 共 61 个点，每轮减去共享 Random 后积分，再对 200 轮取平均。各目录保存逐题预测、逐轮 AUC、配对差值和收益曲线。

## 共享 PB 预测的额外对照

[shared_pb](shared_pb) 的两个方法在每轮共用一个已拟合的原版 Extra Trees。训练时和测试时的预测 PB 都逐行相同。该对照使用历史 PC 和划分，单独观察更换 GL 路由器带来的差异。

## 复现

从仓库根目录执行。historical 使用其中的 results、pc50_same_input/previous_slope_baselines 和预先划分的题号。holdout 使用本次重训后归档的固定留出基线预测；clean_rotating 重训全部基线。

```sh
export OPENBLAS_NUM_THREADS=1
export LOKY_MAX_CPU_COUNT=2
python3 pc50_same_input/run.py historical
python3 pc50_same_input/run.py clean_rotating
python3 pc50_same_input/run.py holdout
python3 pc50_same_input/shared_pb.py
python3 pc50_same_input/check_results.py
```
