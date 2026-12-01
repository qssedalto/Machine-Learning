# 猫狗图像分类（最新版）

当前正式实验使用 ResNet-18 特征与 COPT 支持向量机。详见 [DEEP.md](DEEP.md)（运行命令与结果说明）。所有当前 Python 程序均在此目录，第16章直接引用完整源文件。

| 文件 | 用途 |
| --- | --- |
| deep_study.py | Kaggle 主实验 |
| deep_features.py | 图片读取、特征提取、并行缓存 |
| deep_oxford.py | Oxford 外部评价 |
| image_data.py | 图片扰动、数据哈希、重复图片筛查 |
| training_data.py | PCA、标准化、训练数据增强 |
| robust_model.py | COPT 求解 |
| evaluation.py | 准确率、置信区间、CSV、绘图 |
| test_deep_study.py | 当前程序单元测试 |

原始数据、特征缓存和实验结果仍在原来的 data/ 与 results/（Git 忽略），不移动、不覆盖。前四代完整源码与文档归档在 [legacy/](legacy/ARCHIVE.md)。当前程序不导入旧目录。保留原 requirements.txt 和 CNN 缓存标识，以便继续使用原运行环境及缓存。首次运行或环境变化仍可能需要下载权重或重新提取特征。

从本目录运行：
```bash
uv run --python 3.13 --with-requirements requirements.txt --with torch --with torchvision --with coptpy python deep_study.py --kaggle-zip data/kaggle/train.zip
```

检查代码（不下载模型权重）：
```bash
uv run --python 3.13 --with-requirements requirements.txt --with torch --with torchvision --with coptpy python -m unittest test_deep_study
```
