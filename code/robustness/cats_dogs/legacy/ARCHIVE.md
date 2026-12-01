# 历史版本（第一至第四代）

此目录保存之前的实验入口、辅助模块、测试及原始说明文档。正式第五代程序在上一级，不依赖这里的代码。旧文档中的路径为归档前的路径，作为历史记录保留。

若确需复现旧实验，在仓库根目录执行对应 legacy/ 入口，显式传入上一级的 Kaggle ZIP、缓存目录和单独的输出路径（具体参数用 --help 查看）。旧脚本默认缓存/结果路径以脚本所在目录为基准，故归档后默认位置发生变化。原有 data/ 和 results/ 没有移动；不要用新实验覆盖原结果。归档同时保留旧 requirements.txt、robust_model.py 及 .gitignore，确保旧脚本之间的导入关系完整。

例如：
```bash
cd code/robustness/cats_dogs
uv run --python 3.13 --with-requirements legacy/requirements.txt --with coptpy python legacy/multi_study.py --kaggle-zip data/kaggle/train.zip --cache-dir data/feature_cache --output results/legacy_multi_rerun
```
