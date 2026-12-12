# 086 · 仅含平滑功率源的常速流

直接父模型为 [066](ITERATION_066.md) 初始配置，源码 `fc5dc16b4fd891318572709c0fcaaceb18173dc1`。本组将随时间重复估计的速度换成术前条件 FNO 一次预测的系数，监督从术前图加训练折平均变化出发的多个积分长度的平均速度。关闭二阶差分项，按常速的解析解加回平滑功率源。与 084 及 085 比较时可分离源网络本身的效果。

相较基础 FM-SIA，累计采用共享术前编码、临床 FiLM、多尺度 Fourier 算子、折内平均变化参照、物理单位的功率值与双尺度二阶差分监督。SIA 由共享特征的方向矩和原四项临床量读出非负幅值与双角度相位，采用 012 的训练折初始化、幅值误差与周期轴位损失。

前三患者折各训练 200 轮，按验证图像 MAE 选重。三组共同冻结验证选择后，为所有完整配置报告术后 FRONT、SIA 幅值和轴位的 Test 表现。[文献、查重、推导与预登记](curvature_flow/README.md) · [本轮配方](configs/iteration086.json) · [模型](../cddpm/model/curvature_flow.py) · [验收](../tests/test_curvature_flow.py) · [配对比较](curvature_flow/score.py)
