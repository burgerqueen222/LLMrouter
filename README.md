# PRBench 602 路由实验

[最新实验：相同 50 维 PC 输入下的路由比较](pc50_same_input/README.md)包含逐轮重拟合 PCA、固定留出和共享 PB 预测三组对照，以及完整代码、逐题预测和收益曲线。

602 道题使用 50 维特征，每轮随机留出 121 道测试题。每档使用种子 42–241，共 200 轮。训练使用预先基于全部 602 道题拟合的 PCA 特征和缩放后的 GL。评价使用原始 GL，在 20% 至 80% 的 61 个固定配额上计算相对共享 Random 的收益曲线面积并取逐轮平均。

## 模型结构

![Extra Trees 预测 PB，GS 分支与 RBF 残差分支分别预测 GL，再加权融合](docs/routing-architecture.png)

图中的 51、52 表示包含标签的训练表列数。Extra Trees 接收 50 维题目特征，训练目标为真实 PB。预测出的 PB 与题目特征拼接后形成 51 维输入。

- **上路**用 GS 样本的真实 GL 作为目标，根据 51 维输入预测 GL。
- **下路**用同样的输入训练 RBF 模型，拟合残差 `真实 GL − 预测 PB`。在 PB 样本上，将预测 PB 加上预测残差得到伪 GL。随后用 GS 样本的真实 GL 和 PB 样本的伪 GL 共同训练随机森林，输入为 50 维题目特征。

两路输出加权平均得到最终预测。GS 样本数为 `n` 时，下路权重为 `w = 1 / (1 + (n / 250)²)`，上路权重为 `1 − w`。

## 实验结果

| GS 数量 | Fused | R-learner | DR-learner |
|---:|---:|---:|---:|
| 50 | 0.3117 | −0.2426 | 0.2838 |
| 100 | 0.3487 | −0.0579 | 0.3338 |
| 150 | 0.3875 | 0.1049 | 0.2990 |

## 实验结果图

横轴为主模型使用比例，纵轴为每道测试题相对随机路由的平均原始 GL 增益。

### GS = 50

![GS 为 50 时三种路由方法的平均收益曲线](results/50G_comparison.png)

### GS = 100

![GS 为 100 时三种路由方法的平均收益曲线](results/100G_comparison.png)

### GS = 150

![GS 为 150 时三种路由方法的平均收益曲线](results/150G_comparison.png)

完整汇总、逐轮预测、数据划分和曲线见 [results](results)。两份输入表位于 [dataset](dataset)。使用 Python 3.10，从仓库根目录运行以下命令。

```sh
python3 -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 python3 code/run_fusion_comparison.py --n 50 100 150 --test-size 121 --seed 42 --runs 200 --output rerun
```
