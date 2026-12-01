# 椭球鲁棒 SVM：第二阶段探索实验

保留 study.py 和前一轮全部结果。ellipsoid_study.py 默认使用同一 80/20 分层划分、五折 CV、80 维 PCA，复用已有四组融合特征缓存。对照为 Fusion SVM、固定上一轮椭球（C=100、alpha=.25、lambda=.1）、联合调参椭球、扰动增强 SVM、扰动增强椭球。固定椭球仍重新拟合，不读取测试标签。默认 C=10,100，alpha=.1,.25,.5，lambda=.025,.1,.3；每折 41 个候选，共 205 次求解，加五次最终拟合。椭球形状为归一化二阶矩的收缩平方根；lambda 越大越接近球形。增强训练对每张干净训练图像添加一个确定性选定的中等扰动版本（训练样本行数翻倍，类别平衡权重），与不增强方法区分。

PCA、标准化、椭球形状、半径及增强仅用该折训练数据；普通基线按干净验证准确率选择参数，其余按中等扰动平均平衡准确率最大化，要求干净准确率比普通基线低不超过 2 个百分点。无合格候选时记录约束未满足，固定椭球也报告该状态。单个全局阈值用所选候选的训练折外分数确定，不按测试扰动类型选择，不用测试标签。折外分数来自不同训练折模型，阈值迁移到最终模型未必提高性能；同时报告零阈值与校准结果。校准只保证折外相对于该模型零阈值的干净损失约束，不保证最终测试性能。

额外测试条件：噪声标准差 10/40（中等 20），模糊归一化半径 1/4（中等 2），中心遮挡边长比例 18.75%/56.25%（中等 37.5%），噪声20与模糊2组合，以及 JPEG quality=15。额外条件不用于训练、参数选择或阈值校准；仅对测试图像提取，单次 ZIP 解码生成多个版本并缓存。属于未参与训练的扰动条件，不是独立新图像。原测试集曾用于探索，因此仍不能声称独立确认性实验。

配对比较对每种条件和零阈值/校准分别计算 McNemar 精确 p 值，全体检验 Holm 校正。按类别分层、以图像为单位的配对 bootstrap 95% 百分位区间（默认2000次）；跨扰动平均先对同一图像求均值再重采样，保持相关性。区间是固定已拟合模型的测试样本不确定性，非训练过程不确定性。默认数据类别平衡，逐图像准确率差与平衡准确率差一致。若损坏导致类不平衡，逐图像点估计仍是准确率差，而分层 bootstrap 对两类等权，需留意；本实验完整数据两类各12500。

运行（Python 3.13 + COPT）：
```bash
uv run --python 3.13 --with-requirements code/robustness/cats_dogs/requirements.txt --with coptpy python code/robustness/cats_dogs/ellipsoid_study.py --kaggle-zip code/robustness/cats_dogs/data/kaggle/train.zip
```
默认结果 results/ellipsoid_copt_all_seed42/，拒绝覆盖。可用 --per-class 250 --folds 2 --C 100 --alpha .25 --shrinkage .1 --bootstrap 200 做小规模验证。新增测试扰动缓存会占用磁盘；复跑可复用。完整增强模型求解规模更大，实际运行时间和许可证限制需本机验证。

输出 overall.csv（干净、中等扰动均值、额外扰动均值、最差条件）、image_robustness.csv、paired_comparison.csv、paired_aggregate.csv、validation_folds.csv、validation_summary.csv、selected.json、predictions.csv、split.csv、metadata.json、severity_curves 与 threshold_comparison 的 PNG/PDF。

## 第三阶段

见 [多椭球及 Oxford 外部验证](MULTI.md)。
