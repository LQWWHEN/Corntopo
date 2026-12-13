# 配对术后图像的个体变化与局部细节

[高通后再剔除固定平滑](FILTERED_PROJECTION.md) 用同一高通误差检查局部调整是否超出术前图和平均变化的固定平滑组合。

[个体变化中超出固定平滑的部分](SMOOTH_SUBSPACE.md) 将整图误差改善分为可由简单平滑组合表示的部分和剩余贡献。

[角膜网格的纵轴与双角方向](MERIDIAN_CONVENTION.md) 说明设备顶点、图像中心和双角正弦项的符号，并核对 007、012、013 和 018 的原始实现。

在固定患者划分上逐折保留原生 FRONT 网格、共同术前术后有效区、训练折量程和既有 SSIM 窗口。用 `cddpm/metrics.py` 计算 PSNR、SSIM、RMSE 和 MAE。每折独立计算，随后等权报告折均值和总体标准差。SIA 幅值和周期轴位沿用联合任务的既有评估。

中央完整观测窗的频带评价将预测的个体变化拆成不同空间尺度，同时测量各频带的能量、与本眼实测变化的位置吻合程度，以及相对平均变化的平方误差降幅。固定相位扰动保留每个频点的预测能量，供同眼比较。[空间频带评价协议](RESIDUAL_FREQUENCY.md)

基础 FM-SIA、012 与原始图像 FNO 的三折 Validation 和冻结 Test 档案已按此协议评分。两分区使用相同的训练折参照、中央窗和频带边界。

## 个体变化与局部误差

令 `P` 为患者术前图，`Y` 为真实术后图，`Ŷ` 为预测术后图，`M` 为仅由训练折在各像素平均所得的配对变化 `Y−P`。平均变化只用训练折配对有效像素，并对零支持像素取零。参照图 `P+M` 来自固定平均变化。训练前图和训练后图模板分别按其自身阶段的有效像素平均，未覆盖位置向该模板的最近已覆盖像素填充。

| 指标 | 折内公式和解释 |
|---|---|
| 个体残差 skill ↑ | `1−Σ(Ŷ−Y)²/Σ(Y−P−M)²`。零对应固定参照，正值量化超出参照的平方误差改善比例。每折和使用同掩膜的 MSE 等价排序。 |
| 残差余弦 ↑ | `Σ[(Ŷ−P−M)(Y−P−M)]/√[Σ(Ŷ−P−M)²Σ(Y−P−M)²]`。反映配对空间方向。零预测能量时留空。 |
| 残差 RMS 比，理想值 1 | `√[Σ(Ŷ−P−M)²/Σ(Y−P−M)²]`。反映个体变化振幅是否收缩或放大。 |
| 高通 RMSE ↓（D） | 在有效区计算预测误差与该误差掩膜归一化高斯平滑之差的 RMSE。默认 σ=2 像素，以原始功率单位计算。 |
| 梯度 MAE ↓（D/像素） | 在两个端点均有效的水平和垂直边上计算带符号一阶差分之误差绝对值的平均。 |

原生网格高通和梯度保留仪器噪声及定位偏差的影响。复测或独立测得的临床区域特征可用于后续标定。角膜曲率梯度已有术后重塑研究先例，其临床场景和本评估的像素差分有所不同。[Vinciguerra 等](https://pubmed.ncbi.nlm.nih.gov/24763726/)

`paired_statistics` 接收单眼的预测、真实术后、本人术前、训练折平均变化和布尔共同有效掩膜，图像输入单位为屈光度。`summarize_statistics` 汇总同一折的统计量。正式重复比较可同时报告折间方向及按患者整簇抽样的成对差值区间。每个病例应始终使用本人术前图生成参照。

### 从保存的验证或测试结果复算

从仓库根目录运行，标准输出为折级 JSON，可重定向到私有结果目录。

```text
python fm_sia/research/detail_metrics/score_saved_validation.py --split-file PATH_TO_FROZEN_SPLIT --data-root PATH_TO_DATASET --run PATH_TO_SAVED_RUN
python fm_sia/research/detail_metrics/score_saved_validation.py --partition test --split-file PATH_TO_FROZEN_SPLIT --data-root PATH_TO_DATASET --run PATH_TO_FROZEN_TEST_RUN
```

数据根目录包含 `paired_dataset.xlsx` 和 `raw/FRONT`。单通道 FRONT 归档根目录提供 `config.json` 或 `cv_summary.json` 内的配置，各配置折包含 `normalization.json`、所请求分区的 `best.json` 及 `best/` 下的 `predictions.csv` 和原始功率 `.npy`。默认 `--partition validation` 读取 `validation_results`，指定 `--partition test` 则读取 `test_results`。工具校验患者划分、所请求分区的全部标签和索引，再用原始功率图复核归档四项指标。折内训练模板以训练时所用的 float32 归一化格式重建。若归档保存了模型参照，则逐元素校验一致。结果包含各折参照 SSE 与预测 SSE，单位均为 D²，以及折等权均值和总体标准差。计算在 CPU 完成，所需输入为原始数据和已保存图像预测。测试复算应单独留档。

## 指标压力测试

- 对 `Y−P−M` 施加 1、2、4 像素的掩膜归一化高斯模糊，重新加回 `P+M`。对同一残差作 0.5 倍与 1.5 倍幅度变换，观察空间方向与振幅的分离。
- 在同验证折、同眼别内取不同患者的一对一置换。分别交换术后图和个体残差。交换残差保留受试者本人的术前图与训练平均变化。配对原尺度指标的对照在收件眼原共同有效区上评分，借用图在本身无覆盖处近邻延拓。记录置换保留原分布样本集合的性质。
- 以中央 64×64 数值功率图作为感知距离的辅助范围。AlexNet LPIPS v0.1 使用三个相同通道及 `[-1,1]`。可分别报告全部共同有效的小块，及对共同掩膜无效像素作相同近邻填充的覆盖全队列版本。记录覆盖、填充及裁剪。天生的自然图片特征偏好需要依赖本任务的受控失真来解释。[Zhang 等，CVPR 2018](https://arxiv.org/abs/1801.03924)
- FID 采用相同训练量程、单图各自有效区填充、统一灰度到三通道映射及 TF 兼容 InceptionV3 的 2048 维池化特征。病例重排使任何这类分布指标保持原值。在小折数下，样本协方差的秩和估计偏差也限制了解释。FID 可记录分布差异，保留配对指标承担个体验证。[Heusel 等](https://arxiv.org/abs/1706.08500) · [Chong 与 Forsyth](https://arxiv.org/abs/1911.07023) · [torch-fidelity 特征提取配置](https://torch-fidelity.readthedocs.io/en/latest/registry.html)

受控失真继承医学图像翻译指标研究的校准思路。判断个体功率时，优先联合解读固定平均参照上的残差 skill、残差余弦与 RMS 比，再用高通和梯度诊断定位局部误差。SSIM 覆盖局部结构，配对的物理量纲度量可补充其解释。[Wang 等](https://pubmed.ncbi.nlm.nih.gov/15376593/) · [MR 翻译的受控失真实验](https://doi.org/10.1038/s41598-025-87358-0) · [Konz 等](https://arxiv.org/abs/2404.07318)

## 中央 3 mm 光学读数

[光学评分入口](score_optical_change.py) 在设备顶点周围直径 3 mm 的共同有效圆盘上，读取功率变化的二周期系数，并换算为平轴全柱镜双角向量。每折用训练配对拟合一个复增益，再用同一增益比较两套冻结归档。报告预测光学变化的误差、相对平均变化的技能、稳定光学轴位覆盖及临床向量误差分解。分区由 `--partition` 指定；`--run` 和可选的 `--comparison-run` 分别指向对应的训练验证归档或冻结测试归档。[070 方案](../ITERATION_070.md)

## 同折 LPIPS 与 FID

[感知评分入口](score_perceptual_fold.py) 每次处理一个折。输入为按病例对齐的预测与真实术后功率图，单位均为 D，形状为 `[N,H,W]`，原生 FRONT 图为 `[N,128,128]`。同形状的布尔掩膜取术前和真实术后支持的交集，公共支持上的功率应为有限值。用该折训练集术前与术后有效功率的最小值及最大值减最小值，分别填写 `minimum_D` 与 `scale_D`。至少两对图才能计算样本 FID。

```python
import numpy as np

np.savez("fold.npz",
         prediction_D=prediction_D, target_D=target_D,
         common_mask=pre_mask & post_mask,
         minimum_D=train_minimum_D, scale_D=train_maximum_D - train_minimum_D)
```

```text
python fm_sia/research/detail_metrics/score_perceptual_fold.py fold.npz
```

程序采用 CPU 单线程，依赖与 PyTorch 配套的 torchvision，以及 `lpips==0.1.4`、`torch-fidelity==0.4.0`、NumPy、SciPy 和 threadpoolctl。运行前将公开 AlexNet 权重 `alexnet-owt-7be5be79.pth` 与 TensorFlow 兼容 InceptionV3 权重 `weights-inception-2015-12-05-6726825d.pth` 放入 `torch.hub.get_dir()/checkpoints`。程序校验权重文件的 SHA-256，LPIPS 的 v0.1 线性权重随对应的 Python 包安装。

预测与真值共用原网格上的最近有效像素索引，然后取中央 64×64，并按训练折量程转成 float32、裁剪到 `[0,1]`。配对 LPIPS 复制三通道后映射到 `[-1,1]`，先逐眼计分再取均值。FID 用相同小块映射到 0–255，按 PyTorch 取最近整数后转为 uint8 并复制三通道，再提取 TensorFlow 兼容 InceptionV3 的 2048 维池化特征。float64 协方差平方根迹由中心化、按 `sqrt(N−1)` 缩放后的两个特征矩阵的跨集合 Gram 矩阵奇异值之和计算。历史受控失真的 FID 采用单图自身支持填充，其核与量化相同。

标准输出为 JSON，包括 `lpips_alex`、`fid_2048` 和中央共同支持、填充、裁剪计数。对每个折分别运行并等权汇总折均值与总体标准差，分开报告 Validation 和 Test。重新给图像分配病例并重算共同掩膜，会改变特征集合。仅重排同一批已计算好的特征时，FID 保持不变。

## 跨模型比较

[跨模型评分程序](score_model_panel.py) 在同一患者划分上比较原八个基线、012、066、067，以及术前保持、训练平均术后图和术前图加平均变化三个固定对照。每个模型都从原验证选重对应的功率归档读取。三折缺少原始图时，记录缺项并保留可查的历史常规指标。运行 `score_model_panel.py --runs archives.json --dataset DATASET --partition validation`；冻结测试归档使用 `--partition test`。私有清单按模型名称列出 `validation` 与 `test` 两个目录，路径相对清单文件解析。

报告同时给出相对平均变化的平方误差改善率、高通 RMSE 和扣除共享术前形态后的配对正确率，以及这些指标与 PSNR、SSIM 的方法间秩相关。模型可在局部形态匹配上得分，同时对功率变化幅度预测过大。这三种指标分别保留在结果中。

## 感知指标能否区分平均变化和个体重建

[跨配置对照](perceptual_agreement.py) 复用评分面板和逐折病例配对结果。它回答两个问题。图像指标的排序与个体变化、细节和形态配对的排序有多一致？如果按某一指标判断模型优于术前图加训练折平均变化（P+M），这些配置中有多少同时具备三类配对证据？

[Zhang 等](https://arxiv.org/abs/1801.03924) 用深层特征研究图像之间的感知差异，这里用 LPIPS-Alex 作逐眼比较。[Heusel 等](https://arxiv.org/abs/1706.08500) 提出的 FID 比较两组特征分布。对同一组特征重新分配眼的对应关系，集合均值和协方差不变，因此要单独检查配对。按[Chong 和 Forsyth](https://arxiv.org/abs/1911.07023) 对有限样本偏差的分析，保持同折、同例数和同一提取器，再检查多个指标的排序。

对 Validation、Test 分开运行下列步骤，每次只传入同一分区的信息。

1. 对每个固定配置计算未舍入的三折等权均值。以配置编号为键，将 LPIPS、FID、PSNR、SSIM 和三项配对分数放入 `scores`，字段见 `IMAGE` 和 `PAIRED`。P+M 的四项图像得分单独放入 `baseline`。固定对照不加入模型排序。
2. 若配置在每折的平方误差和高通 RMSE 都严格小于 P+M，且校正配对率的患者重采样 95% 区间下界大于 0.5，将该编号加入 `joint`。
3. 调用 `agreement(scores, baseline, joint)`。函数将误差统一转向，取并列平均秩，按配置计算 Spearman 相关。常数列返回 `None`。另列严格优于 P+M 的项数、与 `joint` 的交集和两侧差集。全配置和仅初始配置分别计算。

### 备注

复合条件与 PSNR 共享平方误差信息，不能据此判定临床有效性。调参项之间存在依赖，相关系数仅作方法间描述。保持每个分区的原始权重和既有选择，跨模型比较不参与调参。

[眼间差异的配对分析](CONDITIONAL_FEATURES.md)在完全相同的填充区域中比较功率像素和 LPIPS 特征，检查扣除术前差异后，预测的个体变化能否对应到正确的眼，以及变化幅度是否合适。

## 平均变化以外的基底表示误差

对每眼取术前和术后共同有效像素，计算术后图相对于「本眼术前图加训练折平均变化」的余量。把基底限制到这组像素上进行正交投影，将预测的平方误差分解为基底无法表达的真实变化、基底内的系数预测误差、预测在基底外的能量以及带符号交叉项。这样可以在 068 和 070 之间区分基底选择与系数预测的影响。[分解实现](basis_projection.py) · [数值核对](test_basis_projection.py)

## 图像与 SIA 的联合概率评分

[高频图像余量与 SIA 的局部协方差对照](CONDITIONAL_COVARIANCE.md) 在相同点预测和边际尺度下，比较术前纹理对空间增量的预测，以及高通双角矩和 SIA 的联合预测。

## 历史方案查重

基础 FM-SIA、012 初始配置和图像 FNO 的冻结预测已在 Validation 和 Test 上完成逐患者误差分解。在同一眼的共同有效域上，同时度量修正方向与实际变化的内积、修正幅度和净平方误差降幅。按患者等权统计误差下降比例，并以去除各折最大贡献者后的均值检查总体改善的集中程度。[逐患者修正评分](CORRECTION_BENEFIT.md)

013 使用训练时分环低阶角向监督，019 使用有效邻边速度梯度目标，046 积分相对于术前的全部变化。此处的配对指标和失真对照用于评价输出端图像，新实验的结构和训练目标由对应迭代登记。[013](../ITERATION_013.md) · [019](../ITERATION_019.md) · [046](../ITERATION_046.md)
