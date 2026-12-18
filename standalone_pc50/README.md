# 独立 50 维 PC 核路由

以 [pc50-kernel-router](https://github.com/burgerqueen222/LLMrouter/tree/pc50-kernel-router) 的两阶段模型为基础。每道新题输入 50 个 PC，模型先预测偏好标签 PB，再直接输出用于路由排序的 GL 分数。

## 方法

1. **根据训练题定标相似度。** 在前 8、15、30 和 50 个 PC 上计算多尺度 RBF 相似度。各尺度的带宽以当轮训练池中抽取的题对平方距离中位数为基准，再乘预设系数。每轮从训练池抽最多 384 道参照题，通过 Nyström 近似构造核特征。
2. **用 PB 池训练偏好预测器。** 输入为 PB 题的 PC，目标为其已有偏好标签 PL。冻结配置将 −1、0、1 编码为 −1、−0.55、1，再拟合带截距的核岭回归。将该模型应用于 GS 题和测试题，分别得到它们的预测 PB。
3. **用 GS 池训练 GL 路由器。** GS 题提供真实 GL。将每道题的预测 PB 减去当轮 GS 题的预测 PB 均值，记为 \(d(x)\)。GL 模型联合拟合基础分与 PB 的修正量，相似题共享更接近的修正系数。

$$
\widehat{GL}(x) = f(x) + [a_0 + a(x)]\,d(x),
\qquad
d(x) = \widehat{PB}(x)-\frac{1}{n}\sum_{i\in\mathrm{GS}}\widehat{PB}(x_i).
$$

训练 GL 时先从真实 GL 减去 $a_0d(x)$，对剩余部分拟合带 PB 交互项的核岭回归。GL 核为 $K(x,x')+5d(x)d(x')[1+K(x,x')]$，其中 $K$ 是根据 PC 计算的语义核。预测时加回 $a_0d(x)$，用最终 GL 分数排序。每轮 PB 池和 GS 池互斥，测试题的真实标签只用于评价。[模型代码](model.py) · [冻结配置](settings.json)

## 实验结果

每轮将测试题按分数排序，计算主模型覆盖比例从 20% 到 80% 时的累计 GL 收益，以测试题数归一化并减去同轮共享的 Random 曲线，再积分得到 AUC。表中是逐轮平均，越高越好。每个数据集内的三种方法共用同一批划分。两个数据集使用各自的 GL 单位。

### HealthBench

4,988 道题，每轮随机留出 500 道测试题。使用数据表提供的 50 个 PC 和 GL 单位。24 个开发种子用于选定配置，另用 152 个种子评价每档。评价种子和本次选型种子互异，题目可能跨轮重复。

| GS 数量 | 独立 PC50 核路由 | R-learner | DR-learner |
|---:|---:|---:|---:|
| 100 | **0.022581** | 0.018863 | 0.018032 |
| 500 | **0.025160** | 0.020688 | 0.020878 |
| 1000 | **0.027749** | 0.022264 | 0.024027 |

[汇总 CSV](results/healthbench_summary.csv) · [逐轮 AUC](results/healthbench_per_seed_auc.csv)

### PRBench 602

每轮随机留出 121 道测试题，每档 200 轮。仅用当轮训练题拟合 50 维 PCA，训练时用当轮 GS 和 PB 标签的标准差定标 GL，评价使用原始 GL。三个 GS 档位均直接使用 HealthBench 的 n=100 配置。

| GS 数量 | 独立 PC50 核路由 | R-learner | DR-learner |
|---:|---:|---:|---:|
| 50 | **0.414867** | −0.192262 | 0.283199 |
| 100 | **0.571258** | −0.008761 | 0.377418 |
| 150 | **0.668390** | 0.159419 | 0.396191 |

[汇总 CSV](results/prbench_summary.csv) · [逐轮 AUC](results/prbench_per_seed_auc.csv)

## 复现

在仓库根目录执行以下命令。脚本按冻结配置重训独立核路由，从归档的 R-learner 和 DR-learner 逐题分数重算对照 AUC。HealthBench 需要提供原始输入表 1_PC50_varstd.csv，脚本会核对文件哈希。PRBench 使用仓库中的输入表和原始向量。

~~~sh
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 python -m standalone_pc50.evaluate healthbench \
  --data /path/to/1_PC50_varstd.csv --output rerun_healthbench
OPENBLAS_NUM_THREADS=1 python -m standalone_pc50.evaluate prbench \
  --output rerun_prbench
~~~

可在 HealthBench 命令加上 <code>--seed 45</code>，或在 PRBench 命令加上 <code>--seed 42</code>，先复跑对应种子的所有 GS 档位。

## PRBench 自适应 GL 选参

复现实验时，可给评价命令加上 <code>--adaptive-gl --all-seeds</code>。这使用种子 42–241，每档 200 轮。PRBench 的两阶段路由采用 V2.1 启发的训练池中位数带宽，并在当轮 GS 上用带截距的闭式留一交叉验证选择 GL 正则化、PB 交互强度和 PB 基础系数。PC 前缀与是否标准化 PB 在 48 个开发种子上确定，另外 152 个种子用于配对复核。HealthBench 使用原来的冻结配置。

[自适应 GL 代码](adaptive_gl.py) · [PRBench 冻结配置](adaptive_gl_settings.json)

### 原方法流程图

![独立 PC50 的训练和预测流程](../docs/standalone-pc50-flow.png)

### PRBench 改进流程图

![PRBench 的训练集带宽定标与 GS 留一选参](../docs/standalone-pc50-adaptive-gl-flow.png)

### 配对结果

每档使用相同的 200 个种子、同一组测试题和固定配额 AUC。HealthBench 的两列来自同一冻结配置的两次运行，逐轮结果一致。

| 数据集 | GS 数量 | 原 PC50 | 自适应配置 | AUC 差值 |
|---|---:|---:|---:|---:|
| HealthBench | 100 | 0.022449 | 0.022449 | 0 |
| HealthBench | 500 | 0.025080 | 0.025080 | 0 |
| HealthBench | 1000 | 0.027630 | 0.027630 | 0 |
| PRBench 602 | 50 | 0.414867 | 0.445461 | +0.030594 |
| PRBench 602 | 100 | 0.571258 | 0.608035 | +0.036777 |
| PRBench 602 | 150 | 0.668390 | 0.697891 | +0.029501 |

PRBench 的总表包含 48 个选型种子。单看另外 152 个复核种子，三个档位分别提升 **+0.041240、+0.034100、+0.013802**。[PRBench 汇总](adaptive_results/prbench_summary.csv) · [HealthBench 汇总](adaptive_results/healthbench_summary.csv) · [PRBench 留出种子汇总](adaptive_results/prbench_holdout_summary.csv)
