# 术前功率图的空间输运与局部功率变化

这是面向 066 个体变化任务的可微端点。直接参照为本眼术前图加训练折平均变化。相较基础 FM-SIA 的原位置功率预测，端点显式求解术前网格上的空间运动，并用沿路径累积的功率源描述局部数值变化。模型输出回到原生坐标。 [066](../ITERATION_066.md) · [图像 metamorphosis](https://doi.org/10.1007/s10208-004-0128-z) · [拉格朗日坐标推导](https://arxiv.org/abs/1409.6573)

六个系数控制平滑、限幅的平面速度。算法沿反向特征线插值术前功率图，并将源项投影到术前图像的一阶输运方向之外。三种端点分别计算有限输运、一阶位移近似和加性低频修正。它们共享术前有效域、平均变化图和源项形状。SIA 向量使用设备原生双角坐标。 [NumPy 参考](reference_operator.py) · [PyTorch 端点](../../cddpm/model/transport_endpoint_core.py)

## 维护入口

`train.py` 用 `--transport_power_endpoint transport|linear|additive` 显式选择一臂。各臂使用 `--image_backbone power_change_fno --mean_change_reference --fusion_method film --image_loss_units diopter --fno_modes 12 12 --fno_hidden_channels 16 --fno_layers 2 --fno_domain_padding 0 --sample_steps 1`，并输入 066 的同四个术前临床字段。固定患者比较在前三折按 200 epoch、无 EMA、每眼一个点端点及图像 MAE 选重。`--sample_steps 1` 指一次点预测。有限输运端点内部固定使用八个空间中点步，另两臂不积分。选重回载由现有 `predict.py` 和 `test_saved_run.py` 按冻结配置重建。 [联合模型](../../cddpm/model/transport_power_endpoint.py) · [三折与选重规则](../ALL_CONFIGURATION_TESTS.md)

三臂共享术前 FRONT、掩膜、固定设备坐标和临床 FiLM 编码。同一个源画像素头、六分量头和物理双角 SIA 头使用同样的参数形状和零初始化。共同像素误差先还原为 D，逐眼计算 MSE 后平均，再加物理 SIA 双分量的 MSE 乘 `lambda_sia`。输运和线性臂将六个系数读为 mm 的速度参数，加性臂将其读为 D 的功率模式系数。源项始终以物理 D 表示。按术前几何计算的边界衰减、投影基和输出支持没有临床依赖。

空间端点算术和固定几何都在维护目录，随冻结 `cddpm` 源码打包。下方公开验收命令保持同名，原研究目录的 PyTorch 入口转发到同一个算术实现。

以下命令在合成张量上比较三种端点，检查亚像素位移、有效域边界、整数插值点的梯度约定、有限差分导数与源项正交性。原型已通过 CPU 合成验收。临床三折性能仍待检验。[验收实现](verify_torch_endpoint.py)

```sh
python fm_sia/research/transport_endpoint/verify_torch_endpoint.py --output transport_checks.json
```

## 三臂个体变化比较

075、076、077 的首项学习率均为 0.0001，SIA 损失权重均为 1。各组独立根据 Validation 结果决定是否调参。获得资格时，前三项依次单独检验学习率 0.00005、0.0002 及 SIA 权重 0.5。若前三项触发组内延展，再分别检验 SIA 权重 2 和学习率 0.0003。各项从同一初始协议改动一个数值。主要三臂对比使用首项配方，所有完成配置在三组验证决策冻结后分别测试。[075](../ITERATION_075.md) · [076](../ITERATION_076.md) · [077](../ITERATION_077.md)

对每眼比较同一组共同有效像素上的术后预测与实测图。先在折内汇总各眼平方误差及训练折平均变化参照的误差，再计算相对参照的改善率。高通 RMSE 使用共同域掩膜归一化的高斯平滑，单位为 D。两个主要比较为有限输运减一阶位移、有限输运减等容量加性修正。两项比较的三折平均改善率差均须为正。每项比较还须至少两折同向、患者簇 95% 区间完全高于零，并且三折平均高通 RMSE 降低，才支持有限输运的作用。2,000 次重采样中，同一患者的双眼及跨折观测始终赋予同一权重。[配对评价器](score_paired_endpoints.py)

```sh
python fm_sia/research/transport_endpoint/score_paired_endpoints.py --partition validation --transport TRANSPORT_TRAIN --linear LINEAR_TRAIN --additive ADDITIVE_TRAIN --split-file FROZEN_SPLIT --data-root DATASET --output PRIVATE_VALIDATION_JSON
```

Test 使用 `--partition test` 和三臂各自冻结的 Test 归档。评价器核对原始选重收据和训练折平均变化图，在分区内逐折复核 PSNR、SSIM、RMSE 和 MAE。输出包含折级差值与配对区间。

## 备注

术前术后的一对扫描可能由不同的位移场和功率源解释。该原型可检验有限输运对端点预测的贡献。要估计真实采集位姿或角膜组织运动，还需要独立对应观测。
