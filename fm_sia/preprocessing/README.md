# FRONT 常规预处理

统一采用 Pentacam 风格的 9 mm 数值圆图。预处理发生在读取训练数据之前。每次检查各自完成，术前、术后、单眼推理共用 [complete_power](pentacam.py)。本流程只处理以 D 为单位、顶点居中的前表面功率数值。保留原折、临床输入和原 SIA 标签。

## 配对队列

在 `fm_sia` 目录下运行。输入根包含 `raw/FRONT` 下的原始 141 × 141 数值图，间隔 0.1 mm，缺失记为 NaN。输出根需为新目录。

~~~sh
python preprocessing/pentacam.py --source "$NATIVE" --output "$PROCESSED" --split-file "$SPLIT"
~~~

- `raw/FRONT` 提供统一的术前与术后功率图。所有圆内点均有效，原有值不变，缺测点按本次检查的已知值补全。圆外为 NaN。
- `observed/FRONT` 提供对应的原始有效位置，供实测区域分层与质控使用。
- `preprocessing.json` 记录流程版本、规则、实测点数、估计点数及输入输出校验值。

训练时使用 `--data_root "$PROCESSED"` 和原患者划分，验证和 Test 读取同一数据根。各折只在训练数据上重新计算图像范围、平均功率变化和回归所需的训练统计量。有效区域模式下的术前术后交集等于完整圆域。SSIM 要求完整的 7 × 7 窗口。不要以颜色、外推提示点、文字或背景构造训练信号。

## 单次检查

[单图命令](prepare_front.py)适用于 141 × 141 原图及从零基位置 (6, 6) 开始的 128 × 128 中心裁剪。只需提供同次检查。运行示例如下。

~~~sh
python preprocessing/prepare_front.py --source "$PRE" --output "$PREPARED"
~~~

用圆图训练的模型在单眼预测时将 `$PREPARED/front.npy` 传给 `cddpm/predict.py` 的 `--pre`。保留 `$PREPARED/observed.npy` 用于质控。单图从原始输入生成，避免从已经补全的图反推实测掩膜。两种入口都保持数组尺寸、坐标、原始功率单位及有效值。

[固定实验说明和方法依据](../research/pentacam_standard/README.md)及[流程定义](../research/pentacam_standard/protocol.json)记录参数、同域对照和验收标准。既往原生域研究继续使用其登记的输入方式。

## 备注

估计点遵循研究约定的归一化高斯补值。厂商未披露完整实现。数字圆图表示和设备报告的图形渲染可分别复核。
