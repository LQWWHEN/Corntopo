# 术前可见域内的图积分条件流

直接参照为 066 的本人术前 FRONT 图加训练折平均变化 $P+M$。这个候选模型拟在逐眼可见像素组成的局部图上，对真实剩余变化 $Y-P-M$ 做条件流匹配。相较基础 FM-SIA，将规则网格上的图像速度替换成沿可见域传播的节点速度，四个术前临床条件和全眼术前表示共同支持独立的物理双角 SIA 预测。[066](../ITERATION_066.md) · [Geometry-Informed Neural Operator](https://proceedings.neurips.cc/paper_files/paper/2023/file/70518ea42831f02afc3a2828993935ad-Paper-Conference.pdf) · [Functional Flow Matching](https://proceedings.mlr.press/v238/kerrigan24a.html)

将原生网格分为步长 6 的重叠 12×12 窗。节点取窗内术前可见像素。在每个窗内以八邻接最短路连接 0.4 mm 内至多 16 个节点，对角边要求两侧正交邻点均可见。匹配对照保留同样节点和逐点边数，从完整方格距离计算邻接。两种图在完整内区给出相同的边，在边界可以选择不同的邻点或路径长度。

拟议训练方法只在窗内所有术前节点都有术后观测时构造真实流路径，术后掩膜用于选取有完整监督的窗。推理时用全部非空术前窗，在原生像素上合并重叠预测。全眼术前表示给出一个 SIA 向量，其模和半角给出幅值及周期轴位。主要判断依据是相对 $P+M$ 的整图个体变化改善率，以及相对同度数对照的边带功率 RMSE。

### 已完成的可行性检查

在冻结前三折各自的训练患者上，已核对完整窗训练覆盖、边带与内区的连边变化，以及逐眼、逐像素的窗入选机会。三折均满足预定的总体覆盖、边带覆盖与图差异条件。部分病例边带监督稀疏，后续须保留这些病例的共同域评分。这一步支持安排候选比较；模型性能须由实际 Validation 和冻结 Test 给出。[训练掩膜盘点代码](window_support.py)

```sh
python fm_sia/research/graph_flow/window_support.py --data-root DATASET --split-file FROZEN_SPLIT --expected-split-sha256 SPLIT_DIGEST --output PRIVATE_MASK_RECEIPT
```

### 备注

覆盖率统计使用训练眼前后图的有效性。病例只有一次术后测量，未观测位置的真实功率和不同窗之间的联合不确定性均无真值可供本比较验证。
