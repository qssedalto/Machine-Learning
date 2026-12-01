# 多椭球鲁棒 SVM 与外部验证

保持前三轮代码和结果不变。以融合特征80维为默认，共六种模型：固定前三轮四个零阈值基准（Fusion、Fixed ellipsoid、Augmented SVM、Augmented ellipsoid）与 Multi ellipsoid、Augmented multi ellipsoid。分扰动类型估计三个收缩椭球，求解共同间隔约束 t >= rho_j ||A_j^T w||，即对不确定集并集取最坏支持函数。各 rho_j = alpha * 单椭球临界半径；不是并集的精确退化临界半径，仍检测常量预测及近零权重。五折验证以干净损失不超过2个百分点为约束，优先最大化三类扰动中最差的折均值，再比较扰动均值；没有满足条件的非退化候选时明确标记约束未满足。默认每折36次求解（4固定+2×2×4×2），180次CV及6次最终拟合；旧缓存全部复用（包含前轮额外测试缓存，前提是版本、划分相同）。固定基准不重新搜索，新增多椭球调参，因此对模型结构的因果归因有限。

先执行：
```bash
uv run --python 3.13 --with-requirements code/robustness/cats_dogs/requirements.txt --with coptpy python code/robustness/cats_dogs/multi_study.py --kaggle-zip code/robustness/cats_dogs/data/kaggle/train.zip
```
输出 results/multi_copt_all_seed42，含 frozen_models.npz（仅数值数组，无 pickle）、CV、内部测试、配对分层 bootstrap 及图。旧内部测试已被观察，仍属探索。

外部验证用 Oxford-IIIT Pet 官方 images.tar.gz 与 annotations.tar.gz，解压为 data/oxford/images/、data/oxford/annotations/。引用 Parkhi et al., Cats and Dogs, CVPR 2012，CC BY-SA 4.0，图片原版权归原作者。先冻结 Kaggle 模型，Oxford 不参与训练、选择、标准化或阈值优化。使用官方 list.txt 的 species 字段；全量可读样本，类别不平衡，主指标为 balanced accuracy。扫描全部 Kaggle ZIP 与 Oxford，排除解码 RGB SHA256 相同或 64 位 dHash 汉明距离<=3的潜在近重复，记录排除名单。近重复规则有误报漏报，不能保证完全无重叠；应人工审查，若后续根据 Oxford 结果修改算法则不能再把它视为未使用外部验证集。跨扰动置信区间按图像配对、分层重采样，固定模型的探索性未校正区间。外部图像会生成全部12种条件，与内部使用同一扰动定义。外部独立运行不重新求解 COPT。
```bash
uv run --python 3.13 --with-requirements code/robustness/cats_dogs/requirements.txt python code/robustness/cats_dogs/external_oxford.py --models code/robustness/cats_dogs/results/multi_copt_all_seed42/frozen_models.npz --kaggle-zip code/robustness/cats_dogs/data/kaggle/train.zip --oxford-root code/robustness/cats_dogs/data/oxford --output code/robustness/cats_dogs/results/oxford_external_seed42
```
输出 overall.csv、image_robustness.csv、predictions.csv、paired_aggregate.csv、excluded.csv、metadata.json、external_comparison.png/pdf。外部只做推断及统计，不需要额外 COPT 许可证。

## 第五阶段

见 [冻结 CNN 特征与鲁棒 SVM](DEEP.md)。
