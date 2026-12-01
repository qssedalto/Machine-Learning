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
| export_examples.py | 从本地真实预测与 ZIP 导出图像对照 |

原始数据、特征缓存和实验结果仍在原来的 data/ 与 results/（Git 忽略），不移动、不覆盖。前四代完整源码与文档归档在 [legacy/](legacy/ARCHIVE.md)。当前程序不导入旧目录。保留原 requirements.txt 和 CNN 缓存标识，以便继续使用原运行环境及缓存。首次运行或环境变化仍可能需要下载权重或重新提取特征。

从本目录运行：
```bash
uv run --python 3.13 --with-requirements requirements.txt --with torch --with torchvision --with coptpy python deep_study.py --kaggle-zip data/kaggle/train.zip
```

检查代码（不下载模型权重）：
```bash
uv run --python 3.13 --with-requirements requirements.txt --with torch --with torchvision --with coptpy python -m unittest test_deep_study
```

## 第16章图表

公开数值图由 `code/matlab/plot_cats_dogs_results.m` 和 `code/matlab/plot_cats_dogs_verified.m` 生成，使用已核验的汇总统计、混淆矩阵、ROC 阶梯顶点与配对区间。不上传逐图预测或原始图片。90.90 秒等是文稿转录，原始 stdout 缺失；五折求解耗时来自验证 CSV，不能代替完整交叉验证耗时。

本地汇报版直接读取 `results/chapter16_materials/figures/` 下已经生成的真实图片 PDF（原目录保留不动且 Git 忽略）。从仓库根目录执行 `latexmk -xelatex -interaction=nonstopmode -file-line-error main.tex` 即可生成含本地样本的 PDF，前提是 MATLAB 数值图已生成。不要提交本地汇报 PDF 或原图，直到确认图片再发布许可。公开 CI 不依赖本地素材。未找到深度 Oxford 验证结果，不补写。
