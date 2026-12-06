# 术前可见域内的图积分条件流

直接参照为 066 的本人术前 FRONT 图加训练折平均变化 $P+M$。模型在逐眼可见像素组成的局部图上，对真实剩余变化 $Y-P-M$ 做条件流匹配。相较基础 FM-SIA，将规则网格上的图像速度替换成沿可见域传播的节点速度，四个术前临床条件和全眼术前表示共同支持独立的物理双角 SIA 预测。[066](../ITERATION_066.md) · [Geometry-Informed Neural Operator](https://proceedings.neurips.cc/paper_files/paper/2023/file/70518ea42831f02afc3a2828993935ad-Paper-Conference.pdf) · [Functional Flow Matching](https://proceedings.mlr.press/v238/kerrigan24a.html)

将原生网格分为步长 6 的重叠 12×12 窗。节点取窗内术前可见像素。在每个窗内以八邻接最短路连接 0.4 mm 内至多 16 个节点，对角边要求两侧正交邻点均可见。匹配对照保留同样节点和逐点边数，从完整方格距离计算邻接。两种图在完整内区给出相同的边，在边界可以选择不同的邻点或路径长度。

训练仅在窗内所有术前节点都有术后观测时构造真实流路径。每眼从可用窗均匀、不放回抽取至多八窗。图像损失先按抽中窗的术前节点数求原单位速度 MSE，再对该眼抽中的窗平均，最后对当前批次中有合格窗的眼等权平均。一个原生点若出现在多个抽中窗内，会在每个窗中接受监督。物理双角 SIA 向量 MSE 覆盖整批病例，包含无合格图像窗的眼。

推理用全部非空术前窗，在原生像素上按固定窗权合并重叠预测。每眼使用四个按标签、种子和编号固定的源，每条轨迹走 16 步 Euler，最终图像为四个端点的均值。全眼术前表示独立给出一个 SIA 向量，其模和半角给出幅值及周期轴位。主要判断依据是相对 $P+M$ 的整图个体变化改善率，以及相对同度数对照的边带功率 RMSE。 [模型实现](../../cddpm/model/graph_flow_endpoint.py)

## 维护入口

通过 `--graph_flow_endpoint geodesic` 或 `--graph_flow_endpoint flat` 选择一臂，归档主干为 `graph_flow`。两臂共享训练折均值参照、临床 FiLM、物理损失和同一患者划分。把 `ARM` 设为对应分支，并为每臂提供独立输出目录。

~~~sh
python fm_sia/cddpm/train.py \
  --excel_path PAIRS --data_root DATASET --split_file FROZEN_SPLIT --save_dir RUN_DIR \
  --graph_flow_endpoint ARM --mean_change_reference --fusion_method film \
  --image_loss_units diopter --lambda_sia 1 --eval_samples 4 --sample_steps 16 \
  --conditions pre_age_years "pre_GENERAL DATA_Cornea Front Astig" \
    "pre_GENERAL DATA_K Max (Front)" "pre_GENERAL DATA_Pachy Min" \
  --k_folds 3 --epochs 200 --best_metric MAE --strict_determinism \
  --validation_only --save_checkpoints --save_predictions
~~~

单眼预测用 `predict.py` 加载同折 `best_image.pth`，提供术前 FRONT、上述顺序的四个原始临床数值，以及与验证归档一致的 `--sample_id`。批量验证与单眼预测复用同一四源计算。SIA 的兼容样本字段重复同一个物理向量。冻结后由 `test_saved_run.py --selected-only` 核验三个验证折再测试所选权重，评分使用原生共同有效像素，不依赖训练窗是否完整。 [单眼预测](../../cddpm/predict.py) · [冻结回载](../../cddpm/test_saved_run.py) · [冻结测试规则](../ALL_CONFIGURATION_TESTS.md)

## 冻结配对评分

以两个初始配置的原始归档为输入，验证阶段给出两个 `train` 路径，冻结测试阶段给出两个对应的 `test` 路径并使用 `--partition test`。保留各运行归档的 `code/fm_sia/cddpm` 和原训练折统计。评分器核验冻结源码、配方、选重和共同图像域，直接使用保存的 $P+M$。 [配对评分入口](score_graph_endpoints.py)

~~~sh
python fm_sia/research/graph_flow/score_graph_endpoints.py \
  --partition validation --geodesic GEODESIC/train --flat FLAT/train \
  --data-root DATASET --split-file FROZEN_SPLIT --output PRIVATE_VALIDATION_JSON
~~~

两个主要终点为有限可见域图相对 $P+M$ 的整图技能，以及术前距离边界不超过 0.4 mm 的共同有效像素上，geodesic 减 flat 的物理 RMSE。折内先汇总 SSE 和像素数，再分别求技能与 RMSE，最后三折等权。2,000 次患者聚类重采样对同一患者的双眼和跨折出现使用同一权重。边带无共同像素的眼保留为零像素；覆盖收据另报全图和边带的逐眼观测比例、完整窗覆盖分位数和零覆盖眼数。机制支持只由 Validation 输出，要求两项折均差和 95% 配对区间均指向预定方向，每项至少两折同向。冻结 Test 使用同一方法报告误差和区间。 [合成评分核验](test_score_graph_endpoints.py)

## 已完成的检查

在冻结前三折各自的训练患者上，已核对完整窗训练覆盖、边带与内区的连边变化，以及逐眼、逐像素的窗入选机会。三折均满足预定的总体覆盖、边带覆盖与图差异条件。部分病例边带监督稀疏，后续须保留这些病例的共同域评分。这一步支持安排候选比较；模型性能须由实际 Validation 和冻结 Test 给出。[训练掩膜盘点代码](window_support.py)

两个分支已在合成数据上通过训练正反向、按图像 MAE 选重、同权重回载、四源聚合和单眼预测一致性检查。 [维护入口合成测试](../../tests/test_graph_flow_integration.py)

```sh
python fm_sia/research/graph_flow/window_support.py --data-root DATASET --split-file FROZEN_SPLIT --expected-split-sha256 SPLIT_DIGEST --output PRIVATE_MASK_RECEIPT
```

### 备注

覆盖率统计使用训练眼前后图的有效性。病例只有一次术后测量，未观测位置的真实功率和不同窗之间的联合不确定性均无真值可供本比较验证。
