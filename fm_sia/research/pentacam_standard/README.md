# 固定补充实验 · 术前与术后统一采用 9 mm 角膜功率圆图

研究问题是同一模型在训练之前就统一两次检查的数值表示，与仅把历史输出转换到相同评价域相比，能否更好地预测术后图、SIA 幅值和轴位。研究保持在第 100 轮。此项固定对照不增加新方案编号，不调参，不据 Test 改选论文模型。完整定义见[预登记](protocol.json)。

## 临床显示与数值处理

OCULUS 的[四图设置](https://www.pentacam.com/fileadmin/user_upload/pentacam.de/downloads/interpretations-leitfaden/Pentacam_Guideline_3rd_0218_k.pdf#page=49)允许显示中央 9 mm。[读图说明](https://www.pentacam.com/fileadmin/user_upload/pentacam.de/downloads/publikationen/sonderdrucke/Pentacam_AAO_2010.pdf#page=7)描述了外推区的黑点或留白提示。[前表面轴向图](https://www.pentacam.com/fileadmin/user_upload/pentacam.de/downloads/interpretations-leitfaden/Pentacam_Interpretation_Guide_Ophth_EN_0624.pdf#page=153)取屈光度值。这里固定使用 Pentacam 风格的数值预处理，保留原单位、顶点、方向与间隔。色带、点纹、文字、边框只在展示时绘制。

[预处理入口](../../preprocessing/pentacam.py)把每次检查单独映射到 9 mm 圆域。对缺测点，采用[高斯归一化卷积](https://user.it.uu.se/~crilu684/Documents/Luengo2000.pdf#page=5)，只用同次检查圆内原有数值。按距离平方取高斯权重，再除以有效权重和。标准差固定为 0.2 mm，沿用父模型平滑功率源时的尺度。原有效位置逐点不变，圆外设为 NaN。额外记录实测支持，供核查使用。无需人口参数和配对信息。

## 直接父版与查重

- **100_P01** 继承 [100_4](../configs/tuning/100_4.json) 的学习率与幅值权重 2，保留 100 的子午线方向残差。作为论文模型的主要对照。
- **100_P02** 继承 [098_1](../configs/tuning/098_1.json) 的学习率与幅值权重 1，保留 098 的缺损环带校正。用于独立配方下的复核。
- 相对基础 FM-SIA，两者均使用术前图加训练折平均变化、四尺度条件 Fourier 功率源、双间隔二阶差分监督、按患者留出的幅值与双角方向回归及 FiLM。此次只替换数据根目录，网络与损失不变。
- 已查重 001–100、调参记录、固定消融与个体化对照。原 090 在 9 mm 范围内统计临床特征，098 在不完整环带拟合方向矩，定位对照改变积分坐标。此次将术前输入、术后目标、支持库、平均变化、训练归一化、损失、选权与评分统一到补全圆域。扫描覆盖特征将变为常量，临床回归可能失去原先可见的信息。

## 使用方式

在 fm_sia 目录下运行以下预处理。输出为新的数据根，原始数据保留。新的单眼推理输入也调用 `complete_power`，只需要一张术前 FRONT 数值图。

~~~sh
python preprocessing/pentacam.py --source "$NATIVE" --output "$PROCESSED" --split-file "$SPLIT"
~~~

将父版命令的 `--data_root` 指向上述新目录。使用原患者十折的前三折，200 epoch、种子 42、无增强和 EMA。全部处理后的 6,361 个圆内点进入监督和主评价，SSIM 要求完整 7 × 7 窗口。两个固定配置分别按验证图像 MAE 选各折权重。全部验证完成后冻结，回载验证通过方可 Test，验收后清理权重。

## 同域比较

对历史父版保留当时冻结的选权和临床预测，只用其预测图本身执行同一圆域变换。新旧预测都与同一张预处理术后图比较，共用同折预处理训练集的图像范围。主效应为 100_P01 减对应 100_4 的物理 MAE。另比较归一化 MAE、RMSE、PSNR、SSIM、幅值 MAE 与 RMSE、向量 RMSE、稳定及非零轴位 MAE。轴位采用 180° 周期，稳定组真实幅值至少 0.1 D，非零阈值 1e-8 D，未定义预测记 90°。

以圆内原始术前术后均有效、术后原有效、术后估计和任一次有补值的区域作分层核查，不参加选权。按三折等权汇总，5,000 次整患者配对重采样，在所有配置和折之间共享重数。Test 另排除曾进入其他折验证的患者作为敏感性分析。各对照同时报告相对于本眼术前图和仅用训练折估计的平均变化的结果。

## 备注

厂商未公布完整补值细节。上述约定便于重复计算，不能据此推断工作站的专有算法。补值点是估计量。SIA 使用原有临床向量标签，不从圆形图反算。数据与定量结果留在私有工作区。
