# 第五阶段：冻结 CNN 特征与鲁棒 SVM

Oxford 前一轮 7349 张均通过当前重复筛查。单椭球相对普通融合 SVM 中等扰动平衡准确率差 4.14 pp（探索性配对95%区间 3.56–4.79 pp）；多椭球相对单椭球差 0.04 pp（区间包含零）。因此本阶段固定单椭球收缩系数 .1，重点提高表示能力而非扩大不确定集结构。

采用 torchvision ResNet-18 IMAGENET1K_V1，移除全连接分类头，平均池化输出512维，冻结全部参数和 BN 状态。官方权重预处理（resize256/center crop224/normalize），不训练神经网络；PCA默认80维、标准化及椭球估计只用各训练折，COPT 拟合四种 SVM。预训练监督数据包括猫狗类别，可能与实验图像存在未知重叠；不得称作从零训练的同等比较或完全独立验证。Oxford 已观察过，继续使用仅为探索性跨域对照；最终确认需新数据和预先锁定方案。

默认使用 Apple MPS（不可用时明确显示 CPU；指定 mps 时不可用直接报错），MPS 默认 batch128 / CPU 默认 batch32，float32，首次自动下载官方权重。每批推理，不保存原图，不回退求解器。缓存键含数据哈希、样本顺序、条件、权重哈希、库版本、设备及 batch size。训练四种条件、额外八种条件只用于测试；保留与传统实验相同的扰动定义和划分。损坏 Kaggle 图像直接报错以避免改变配对样本。

四种模型：CNN SVM、CNN ellipsoid、CNN augmented、CNN augmented ellipsoid。C=1,10,100，alpha=.025,.1,.25；五折共120次求解+4次最终拟合。普通 SVM 最大化干净验证平衡准确率；其他模型在相对基线干净损失不超过2 pp的候选中最大化最差中等扰动条件，再比较均值，若无可行候选标记。增强仍每张训练图片额外配一个中等扰动版本。输出固定模型的分层配对 bootstrap 区间，未作多重比较校正。与传统特征比较属于额外监督预训练+不同预处理的整体管线比较，而非仅孤立特征因果效应。

运行：
```bash
uv run --python 3.13 --with-requirements code/robustness/cats_dogs/requirements.txt --with torch --with torchvision --with coptpy python code/robustness/cats_dogs/deep_study.py --kaggle-zip code/robustness/cats_dogs/data/kaggle/train.zip
```
可加 --per-class 100 --folds 2 --C 10 --alpha .1 --batch-size 16 进行小规模验证，缓存独立。MPS内存不足可减小 batch，或显式 --device cpu；缓存会随设备和 batch 改变；worker 数及预取深度不改变特征定义或缓存键。全量默认结果 results/deep_copt_all_seed42，非空目录拒绝覆盖。提取比传统 HOG 更重，具体耗时需本机测量。

Oxford 跨域评价：
```bash
uv run --python 3.13 --with-requirements code/robustness/cats_dogs/requirements.txt --with torch --with torchvision python code/robustness/cats_dogs/deep_oxford.py --models code/robustness/cats_dogs/results/deep_copt_all_seed42/frozen_models.npz --kaggle-zip code/robustness/cats_dogs/data/kaggle/train.zip --oxford-root code/robustness/cats_dogs/data/oxford --output code/robustness/cats_dogs/results/deep_oxford_seed42
```
校验权重及库版本，复用同一预处理，重新检查 Kaggle/Oxford 重叠，不重新拟合。输出 overall.csv、image_robustness.csv、predictions.csv、paired_aggregate.csv、metadata.json 和 comparison.png/pdf；训练还输出 CV、划分、冻结模型及选定参数。

参考： https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html ；https://docs.pytorch.org/docs/stable/notes/mps.html

## Apple Silicon 吞吐量优化

MPS 推理仍在主线程执行；最多8个 CPU 预处理线程并行读取 ZIP、解码、扰动和 torchvision 预处理。使用有界队列，GPU 处理当前批次时预取下一批，保持样本顺序。默认预取4批，MPS 下 Torch CPU 算子单线程以避免嵌套线程争用。可使用 --workers 8 --batch-size 128 --prefetch-batches 4，或在16GB机器内存压力仍绿色时试 --batch-size 256 --prefetch-batches 6。--zip-in-memory 可将压缩 Kaggle ZIP 读入内存（可选，不保证提速）。不关闭 MPS 内存保护，不使用半精度或改变科学实验。若内存不足，降低 batch 或预取；已经完整保存的旧 batch64 缓存可用 --batch-size 64 复用。

进度条报告 views/s 与主线程等待预处理比例，完成时输出推理（含传输）时间、等待时间及 MPS 内存快照；不是 GPU 利用率或峰值内存。吞吐量依赖具体设备和数据，需本机对比。旧运行中的未完成缓存不会被新进程接管；保留原输出目录，若非空用新 --output。

## 目录整理

当前程序独立使用 image_data.py、training_data.py、evaluation.py 和 robust_model.py；前四代归档至 legacy/。未改变 CNN 特征定义、缓存键、扰动或训练与评估方法，移除了第五代未使用的多椭球矩阵计算。所有数据和实验结果保留原路径。已存在的非空输出目录仍不可覆盖。
