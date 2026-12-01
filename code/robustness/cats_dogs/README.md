# 鲁棒 SVM：猫狗二分类实验

本实验对应 Issue #5、PR #6 中的 SVM 鲁棒性研究。目标是在真实图像数据上复现普通线性 SVM 与具有显式扰动约束的鲁棒 SVM，并比较二者的分类性能。

新版多特征、自适应半径、椭球与 Nyström 对照实验见 [优化实验](STUDY.md)。原程序保留为基准。

## 1. 数据与降维

采用 [Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/)，使用官方 annotations/list.txt 中的 species 字段：1 为猫，2 为狗。默认随机选择每类 800 张可读取图像，猫记为 -1，狗记为 +1。默认训练集 1280 张、测试集 320 张，分层随机划分，随机种子 42。这里是重新划分的物种二分类实验，不是官方品种分类基准。

灰度图等比例缩放并填充至 64×64（4096 个像素），提取 1764 维 HOG 特征，再使用 PCA 降至 40 维并标准化。PCA 与标准化参数只在训练集拟合，测试集仅作变换。

另支持 [Kaggle Dogs vs. Cats](https://www.kaggle.com/competitions/dogs-vs-cats/data) 的原始 train.zip（最多 25,000 张有标签图像）。直接读取 ZIP，无需解压。test1.zip 无公开标签，sampleSubmission.csv 仅为提交模板，两者不用于本次独立测试集评价。

## 2. 模型

普通软间隔 SVM：

$$
\min_{w,b,\xi}\ \frac12\|w\|_2^2+\frac Cn\sum_{i=1}^n\xi_i
$$

$$
y_i(w^\top z_i+b)\ge 1-\xi_i,\qquad \xi_i\ge0.
$$

若每个训练特征允许独立扰动 $\|\delta_i\|_2\le\rho$，则要求所有允许的扰动都满足间隔约束：

$$
\min_{\|\delta_i\|_2\le\rho}y_i[w^\top(z_i+\delta_i)+b]
=y_i(w^\top z_i+b)-\rho\|w\|_2.
$$

因此鲁棒模型的约束为

$$
y_i(w^\top z_i+b)\ge1-\xi_i+\rho\|w\|_2,\qquad \xi_i\ge0.
$$

引入辅助变量 $t\ge\|w\|_2$ 后，使用 CVXPY 建立带二阶锥约束的凸二次优化问题，可调用 CLARABEL 或 COPT 求解器（默认 CLARABEL）。两模型目标函数和数据相同，普通 SVM 取 $\rho=0$，鲁棒 SVM 默认 $\rho=0.5$，两者均固定 $C=10$（平均 hinge 损失的系数，与库中按损失求和的 C 定义不同）。这些是预先指定的初始实验参数，不从测试集挑选最优值。

## 3. 运行

从仓库根目录运行（使用 uv，无需修改教材的 Python 环境）：

```bash
uv run --python 3.13 --with-requirements code/robustness/cats_dogs/requirements.txt python code/robustness/cats_dogs/experiment.py --smoke
```

上面的命令仅使用合成特征检查代码、求解器和结果输出，不能作为猫狗分类的实验数据。

在[数据集官方网站](https://www.robots.ox.ac.uk/~vgg/data/pets/)下载 images.tar.gz 和 annotations.tar.gz（合计约 800 MB），解压到以下目录：

```text
code/robustness/cats_dogs/data/
├── images/
│   └── *.jpg
└── annotations/
    └── list.txt
```

运行真实实验：

```bash
uv run --python 3.13 --with-requirements code/robustness/cats_dogs/requirements.txt python code/robustness/cats_dogs/experiment.py
```

可用 --data 指定其他数据目录；--per-class、--components、--C、--rho、--seed 与 --repeats 可调整实验。数据和输出默认不提交到 Git。

### 使用 COPT

COPT 支持二阶锥规划；CVXPY 通过可选依赖 coptpy 调用它，不改变模型、数据划分或超参数。

```bash
uv run --python 3.13 --with-requirements code/robustness/cats_dogs/requirements.txt --with coptpy python code/robustness/cats_dogs/experiment.py --solver COPT --smoke --verbose-solver
```

真实数据运行时去掉 --smoke。需要有效许可证时，按照 [COPT 官方发布页](https://github.com/COPT-Public/COPT-Release) 配置；不要将许可证文件提交到 Git。COPT 未安装或求解失败时直接报告错误，不自动切换到 CLARABEL。

COPT 默认结果分别保存在 results/smoke_copt/、results/pets_copt/，不覆盖原 CLARABEL 实验。metadata.json 记录实际求解器、目标值、约束残差、求解器耗时（若接口提供）和包含 CVXPY 转换开销的 wall time。比较求解器时保持相同数据和参数；耗时应重复测量，不应根据单次运行判断速度优势。

### 使用 Kaggle 的 train.zip

将已经下载的 train.zip 放到任意本地位置，不需要重新下载。以下示例假设文件在实验的 data/kaggle/ 目录：

```bash
uv run --python 3.13 --with-requirements code/robustness/cats_dogs/requirements.txt --with coptpy python code/robustness/cats_dogs/experiment.py --kaggle-zip code/robustness/cats_dogs/data/kaggle/train.zip --solver COPT
```

默认使用全部可读取的有标签图像，预计 20,000 张训练、5,000 张测试；损坏图片过滤后以实际样本数为准。可加 --per-class 1000 进行小规模求解检查（首次仍会缓存整个 ZIP 的 HOG 特征）。特征缓存位于 data/feature_cache/，按 ZIP SHA-256、特征配置及库版本区分；PCA 与标准化仍须在每次训练集上重新拟合。默认输出为 results/kaggle_copt/，小规模实验另存为 results/kaggle_1000_per_class_copt/。

首次特征提取显示进度条，随后输出 PCA、求解、扰动评价阶段的进度。完整数据的 COPT 求解可能需要支持相应模型规模的许可证；不自动降级到其他求解器。请遵守竞赛的非商业研究和禁止擅自重新发布图片的条款，不上传 ZIP 或原图。

## 4. 测试与鲁棒性分析

- 干净测试集：准确率、平衡准确率、以狗为正类的精确率与召回率、宏平均 F1 和混淆矩阵。
- 随机特征扰动：在标准化 PCA 空间内，分别取 L2 半径 0、0.25、0.5、1、2，每个半径重复 20 次；两个模型共享相同的扰动，实现配对比较。
- 最坏情形：对每个测试样本计算 $y_i(w^\top z_i+b)-r\|w\|_2$。严格大于零则保证其在半径 $r$ 内分类正确。零间隔按未通过证书处理。
- 随机扰动准确率的标准差描述固定测试集上的扰动重复波动，不是独立数据抽样的置信区间。

| 输出 | 内容 |
|---|---|
| split.csv | 样本与训练/测试划分 |
| clean_metrics.csv | 干净测试集指标、混淆矩阵计数 |
| robustness.csv | 扰动准确率均值、标准差及最坏情形认证准确率 |
| metadata.json | 参数、PCA 解释方差、求解状态、约束残差 |
| confusion_matrices.png | 两个模型的混淆矩阵 |
| robustness.png / .pdf | 性能随扰动半径的变化 |
| roc.png / .pdf | ROC 曲线及 AUC |
| predictions.csv | 两模型逐样本决策分数与预测 |

混淆矩阵也输出 PDF，clean_metrics.csv 增加 ROC-AUC 与特异度。

真实结果保存在 results/pets/；合成测试单独保存在 results/smoke/。本阶段只讨论标准化低维特征上的 L2 扰动，不声称能抵抗原始像素空间攻击、错误标签或异常值，也不预设鲁棒模型一定提高准确率。实际实验数据生成之前不填写任何准确率。

## 5. 参考文献

- Parkhi et al. [Cats and Dogs](https://www.robots.ox.ac.uk/~vgg/data/pets/), CVPR 2012（数据集）。
- Xu, Caramanis & Mannor. [Robustness and Regularization of Support Vector Machines](https://www.jmlr.org/papers/v10/xu09b.html), JMLR 2009（鲁棒优化与正则化的理论背景）。本实验采用独立 L2 不确定集，是一个明确的鲁棒 SVM 实例，不宣称逐项复现该论文的全部模型和实验。
