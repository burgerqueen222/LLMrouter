# PRBench 602 模型路由

在金标评价（GS）有限、偏好评价（PB）较多时，用题干预测强模型相对弱模型的金标收益（GL），再按预测收益决定哪些题分给强模型。本仓库的主实验比较 **50 维变系数核路由器**、原 Fused 路由器和 Meta-Router 的 R-learner、DR-learner。

[独立 PC50 核路由的跨数据集报告](standalone_pc50/README.md)记录了训练集带宽定标、两阶段模型实现，以及在 HealthBench 和 PRBench 602 上与 R-learner、DR-learner 的配对比较。

两阶段随机森林实验按数据集和金标预算选出的参数见 [两阶段随机森林调参结果](standalone_pc50/README.md#两阶段随机森林调参结果)。

## 模型

![50 维 PC 路由器的 PB 预测与 GL 校正流程](docs/pc50-router.png)

1. **预测 PB。** 在偏好训练集上用核岭回归从题干特征预测 PB。相似度取前 8、15、30 和 50 个主成分上四个 RBF 核的平均。
2. **拟合 GL。** 用金标训练集联合学习基础分 $f(x)$ 和题目相关的系数 $a(x)$。令 $d(x)$ 为该题的预测 PB 减去金标训练集上的预测 PB 均值，最终路由分数为 $\widehat{GL}(x)=f(x)+a(x)d(x)$。

预测新题时只需输入题干的 50 个主成分。两阶段的实现见 [router.py](pc50_same_input/router.py)。

## 主结果

PRBench 共 602 道题。每轮留出 121 道测试题，三个 GS 档位各运行 200 轮。各方法逐轮共用题目划分、50 维输入和随机基线。PCA 仅在当轮训练池上拟合，GL 训练缩放仅使用当轮可见标签。

按预测 GL 排序，在强模型使用比例 20%～80% 的 61 个固定配额上，计算每道测试题相对共享随机基线的原始 GL 增益曲线面积，再对各轮取平均。AUC 越高越好。

| GS 数量 | 原 Fused | R-learner | DR-learner | 新 50 维核路由 | 新路由相对 DR 的差值 |
|---:|---:|---:|---:|---:|---:|
| 50 | 0.3204 | −0.1923 | 0.2832 | **0.3823** | +0.0991 |
| 100 | 0.3552 | −0.0088 | 0.3774 | **0.5780** | +0.2005 |
| 150 | 0.4138 | 0.1594 | 0.3962 | **0.6578** | +0.2616 |

![三个 GS 档位的固定配额收益曲线](pc50_same_input/clean_rotating/gain_curves.png)

[主实验汇总](pc50_same_input/clean_rotating/summary.csv) · [逐轮 AUC](pc50_same_input/clean_rotating/per_seed_auc.csv) · [配对差值](pc50_same_input/clean_rotating/paired.csv)

## 消融与固定留出

| GS 数量 | 只用金标 | 全局 PB 系数 | 随题变化的 PB 系数 | 仅用前 8、15、30 维核的变系数版本 |
|---:|---:|---:|---:|---:|
| 50 | 0.3296 | 0.3432 | 0.3823 | 0.3985 |
| 100 | 0.5259 | 0.5377 | 0.5780 | 0.6014 |
| 150 | 0.6107 | 0.6215 | 0.6578 | 0.6845 |

在每轮重抽测试题的实验里，变系数版的平均 AUC 在三个 GS 档均高于全局系数版。省去 50 维核的版本在这组实验里得分更高。另一个固定 121 题的对照中，新 50 维路由相对原 Fused 的平均差值依次为 +0.1261、+0.0856、+0.0471，按题目配对重抽样得到的三个 95% 区间均包含 0。这批固定留出题来自此前已经评估过的 PRBench 602 道题。

[完整实验说明](pc50_same_input/README.md) · [固定留出结果](pc50_same_input/holdout/summary.csv) · [固定留出置信区间](pc50_same_input/holdout/paired_task_bootstrap.csv) · [共享 PB 预测对照](pc50_same_input/shared_pb/summary.csv)

## 复现主实验

使用 Python 3.10，在仓库根目录运行以下命令。数据和原始向量已收入 [dataset](dataset)，执行时会重新生成 `pc50_same_input/clean_rotating/` 中的结果。

```sh
python3 -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 LOKY_MAX_CPU_COUNT=2 python3 pc50_same_input/run.py clean_rotating
```

[原 Fused 的历史结果](results) · [原 Fused 结构图](docs/routing-architecture.png)
