# 鲁棒 SVM 优化实验（Python / COPT）

保留 experiment.py 和旧结果；新版 study.py 是独立的探索性对照实验。完整 Kaggle 数据默认使用全部 25,000 张，80/20 分层划分，随机种子 42；训练部分再进行五折交叉验证。原 5,000 张测试图像已被观察过，因此本次不是独立确认性实验；改变随机种子也不能创造从未观察过的独立数据。

## 模型及参数选择

比较 HOG 线性 SVM（40 维）、融合线性 SVM（80 维）、自适应球形鲁棒 SVM、椭球鲁棒 SVM、Nyström RBF 近似 SVM（128 维）及其鲁棒版本。融合特征采用 128×128 RGB、1764 维 HOG（16 像素 cell）、40 维分块 LBP 和 48 维 HSV 直方图，三个块分别 L2 归一化。每折 PCA、标准化、Nyström 映射及椭球估计只使用该折训练数据。

使用类别平衡 hinge 损失，权重 $a_i=1/(2n_{y_i})$。令 $m=\sum_i a_i y_i z_i$，球形临界半径为 $\|m\|_2$。椭球 $\delta=A u$ 的临界值为 $\|A^{-1}m\|_2$（A 可逆）。在零权重、零偏置处 hinge 损失均处于线性区，次梯度条件为 $m\in\rho A B_2$；类别平衡权重使偏置次梯度为零。达到临界值后零权重最优。默认训练半径为临界值的 0.1、0.25、0.5、0.75 倍，C 取 1、10、100。

椭球形状由训练折最多 1500 张图片的三种配对特征变化的二阶矩估计，加入 10% 单位矩阵收缩并归一化平均特征值；不是概率覆盖置信域。验证拒绝近零权重或常量预测。普通模型选择平均干净平衡准确率最高的 C；鲁棒模型在干净平衡准确率比对应普通模型低不超过 2 个百分点的候选中，选择三种图像扰动平均平衡准确率最高的参数。如果不存在符合约束的候选，报告约束未满足并选择非退化候选中扰动指标最高者。不会用测试集选择参数。

## 图像扰动与比较

噪声：原始 RGB 图像加标准差 20 的确定性高斯噪声；模糊：高斯半径按图像长边归一化到 128 像素时的 2 像素；遮挡：中心 37.5% 宽高矩形置为 127。三个扰动均在原图上施加，随后再提取各自描述符。同一图像及扰动在模型间共享。只报告这三种固定强度下的经验鲁棒性。不同表示空间的 L2 认证准确率不能直接横向比较；Nyström 证书不代表原像素空间认证。

## 运行

```bash
uv run --python 3.13 --with-requirements code/robustness/cats_dogs/requirements.txt --with coptpy python code/robustness/cats_dogs/study.py --kaggle-zip code/robustness/cats_dogs/data/kaggle/train.zip
```
默认 COPT，不自动回退。首次构建八组特征缓存（两个描述符、干净及三类扰动），磁盘和内存开销明显高于旧版；后续参数调整可复用缓存。旧版干净 HOG 缓存复用。小规模调试可加 --per-class 250 --folds 2 --C 10 --alpha 0.25 0.5（首次仍缓存所有图像）。默认输出 study_copt_all_seed42；目录非空时拒绝覆盖，请用 --output 指定新的结果目录。完整默认验证约 5 × 45 = 225 次求解，再拟合六个模型。

输出：validation_folds.csv、validation_summary.csv、selected.json、split.csv、clean_metrics.csv、image_robustness.csv、predictions.csv、feature_certificates.csv、paired_clean_comparison.csv、metadata.json，以及 ROC、混淆矩阵、图像扰动对比和验证敏感性 PNG/PDF。McNemar 精确检验为固定测试集配对比较，未做多重比较校正，仅探索性。五折标准差不是独立样本置信区间。真实结果必须运行后获得，不预设精度提高。

测试：`uv run --python 3.13 --with-requirements code/robustness/cats_dogs/requirements.txt python -m unittest discover -s code/robustness/cats_dogs -p 'test_*.py'`。

## 第二阶段

进一步优化见 [椭球鲁棒 SVM 第二阶段](ELLIPSOID.md)，保留本阶段结果和缓存。
