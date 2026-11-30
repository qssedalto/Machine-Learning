# 机器学习
本仓库为中文机器学习学习笔记，正文包括摘要、引言、符号说明、十个理论主题与参考文献。以数学定义、模型原理、关键公式和适用条件为主，配合图形与实例说明，不设置手算习题或独立实验报告章节。

阅读入口：[main.pdf](main.pdf)（构建产物可能暂时落后于源码）；主文件：[main.tex](main.tex)；版式：[config/preamble.tex](config/preamble.tex)；参考文献：[references.bib](references.bib)。

## 核心理论章节

| 章节 | 主题 | 核心内容 | 正文 |
|---|---|---|---|
| 1 | 机器学习基础 | 特征、模型、损失函数与经验风险 | [基础](chapters/foundations.tex) |
| 2 | 线性回归与最小二乘 | RSS、MSE、导数与正规方程 | [最小二乘](chapters/least_squares.tex) |
| 3 | 梯度下降法 | 学习率、迭代与梯度 | [梯度下降](chapters/gradient_methods.tex) |
| 4 | 逻辑回归 | Sigmoid、似然、交叉熵 | [逻辑回归](chapters/logistic_regression.tex) |
| 5 | 模型评价 | 泛化、交叉验证、数据泄漏 | [模型评价](chapters/generalization.tex) |
| 6 | 正则化 | Ridge、Lasso、L1/L2、参数收缩 | [正则化](chapters/regularization.tex) |
| 7 | 决策树 | 信息熵、信息增益、基尼指数、剪枝 | [决策树](chapters/decision_trees.tex) |
| 8 | Bagging 与随机森林 | Bootstrap、OOB、预测相关性与方差 | [随机森林](chapters/random_forest.tex) |
| 9 | AdaBoost | 加权错误率、指数损失、权重更新 | [AdaBoost](chapters/adaboost.tex) |
| 10 | 支持向量机 | 最大间隔、凸二次规划、对偶、KKT、SMO、软间隔与核函数 | [SVM](chapters/support_vector_machines.tex) |

## 源码组织与维护

main.tex 负责摘要、目录、引言、符号说明、十个理论章节及参考文献的顺序装配。chapters/ 每个正式章节各有一个 tex 文件。config/preamble.tex 统一字体、页边距、数学公式、图表和引用设置。appendices/notation.tex 是置于正文前部的常用符号表；appendices/development_log.tex 保存历史修订记录（不纳入正式教材）；references.bib 保存四种既有教材参考资料。

[引言与分析框架](chapters/introduction.tex)

code/ 包含配套 Python 数值实验，requirements.txt 列出实验依赖。多项式实验使用固定随机种子 20261109，正文表格与脚本采用同一数据生成机制和候选次数；结果仅用于构造数据上的数值验证。

## 编译

项目使用 ctexart、XeLaTeX 与 Biber。保留整个目录结构，设置 main.tex 为根文件。在具备完整 LaTeX 发行版的环境中可执行：

    latexmk -xelatex -interaction=nonstopmode -file-line-error main.tex

## MATLAB 科研绘图

GitHub Actions 使用 MathWorks 官方 Actions 安装原生 MATLAB R2026b Update 1、Statistics and Machine Learning Toolbox 与 Optimization Toolbox。公开项目通常由官方 Action 提供非转换类产品的批处理授权，无需个人许可证。指定发行版若不可用，应按官方安装日志调整，不使用 Octave 替代。

本地 MATLAB 在仓库根目录运行：

    run('code/matlab/run_all_figures.m')

当前入口使用固定随机种子生成独立训练集与测试集，通过 fitcsvm 拟合线性与高斯核 SVM，输出 figures/svm/ 下的 PDF、可编辑 FIG、评价指标 CSV 及实际 MATLAB 版本记录。

工作流按顺序执行原有七个 Python 检查、MATLAB 绘图、输出校验、XeLaTeX/Biber 编译。成功后上传 PDF 与 MATLAB artifacts，并在 main 分支同步 main.pdf、图形 PDF、CSV 和版本记录。FIG 保留于构建产物。发布步骤检查源码版本，防止旧构建覆盖新提交。
