# PRBench 602 路由实验

602 道题使用 50 维特征，每轮随机留出 121 道测试题。每档使用种子 42–241，共 200 轮。训练使用预先基于全部 602 道题拟合的 PCA 特征和缩放后的 GL。评价使用原始 GL，在 20% 至 80% 的 61 个固定配额上计算相对共享 Random 的收益曲线面积并取逐轮平均。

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
