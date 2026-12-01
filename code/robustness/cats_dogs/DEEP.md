# 第五阶段：冻结 CNN 特征与鲁棒 SVM

Oxford 前一轮 7349 张均通过当前重复筛查。单椭球相对普通融合 SVM 中等扰动平衡准确率差 4.14 pp（探索性配对95%区间 3.56–4.79 pp）；多椭球相对单椭球差 0.04 pp（区间包含零）。因此本阶段固定单椭球收缩系数 .1，重点提高表示能力而非扩大不确定集结构。

采用 torchvision ResNet-18 IMAGENET1K_V1，移除全连接分类头，平均池化输出512维，冻结全部参数和 BN 状态。官方权重预处理（resize256/center crop224/normalize），不训练神经网络；PCA默认80维、标准化及椭球估计只用各训练折，COPT 拟合四种 SVM。预训练监督数据包括猫狗类别，可能与实验图像存在未知重叠；不得称作从零训练的同等比较或完全独立验证。Oxford 已观察过，继续使用仅为探索性跨域对照；最终确认需新数据和预先锁定方案。

默认使用 Apple MPS（不可用时明确显示 CPU；指定 mps 时不可用直接报错），batch64，float32，首次自动下载官方权重。每批推理，不保存原图，不回退求解器。缓存键含数据哈希、样本顺序、条件、权重哈希、库版本、设备及 batch size。训练四种条件、额外八种条件只用于测试；保留与传统实验相同的扰动定义和划分。损坏 Kaggle 图像直接报错以避免改变配对样本。

四种模型：CNN SVM、CNN ellipsoid、CNN augmented、CNN augmented ellipsoid。C=1,10,100，alpha=.025,.1,.25；五折共120次求解+4次最终拟合。普通 SVM 最大化干净验证平衡准确率；其他模型在相对基线干净损失不超过2 pp的候选中最大化最差中等扰动条件，再比较均值，若无可行候选标记。增强仍每张训练图片额外配一个中等扰动版本。输出固定模型的分层配对 bootstrap 区间，未作多重比较校正。与传统特征比较属于额外监督预训练+不同预处理的整体管线比较，而非仅孤立特征因果效应。

运行：
```bash
uv run --python 3.13 --with-requirements code/robustness/cats_dogs/requirements.txt --with torch --with torchvision --with coptpy python code/robustness/cats_dogs/deep_study.py --kaggle-zip code/robustness/cats_dogs/data/kaggle/train.zip
```
可加 --per-class 100 --folds 2 --C 10 --alpha .1 --batch-size 16 进行小规模验证，缓存独立。MPS内存不足可减小 batch，或显式 --device cpu；缓存会随设备和 batch 改变。全量默认结果 results/deep_copt_all_seed42，非空目录拒绝覆盖。提取比传统 HOG 更重，具体耗时需本机测量。

Oxford 跨域评价：
```bash
uv run --python 3.13 --with-requirements code/robustness/cats_dogs/requirements.txt --with torch --with torchvision python code/robustness/cats_dogs/deep_oxford.py --models code/robustness/cats_dogs/results/deep_copt_all_seed42/frozen_models.npz --kaggle-zip code/robustness/cats_dogs/data/kaggle/train.zip --oxford-root code/robustness/cats_dogs/data/oxford --output code/robustness/cats_dogs/results/deep_oxford_seed42
```
校验权重及库版本，复用同一预处理，重新检查 Kaggle/Oxford 重叠，不重新拟合。输出 overall.csv、image_robustness.csv、predictions.csv、paired_aggregate.csv、metadata.json 和 comparison.png/pdf；训练还输出 CV、划分、冻结模型及选定参数。

参考： https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html ；https://docs.pytorch.org/docs/stable/notes/mps.html
