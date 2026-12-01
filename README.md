# Machine Learning · 机器学习

> 从数据中寻找规律，在数学中理解规律，让模型学会预测未知。

![LaTeX](https://img.shields.io/badge/LaTeX-XeLaTeX-008080?style=flat-square)
![MATLAB](https://img.shields.io/badge/MATLAB-Scientific_Visualization-E16737?style=flat-square)
![Python](https://img.shields.io/badge/Python-Numerical_Experiments-3776AB?style=flat-square)
![Language](https://img.shields.io/badge/Language-Simplified_Chinese-blue?style=flat-square)
![Status](https://img.shields.io/badge/Status-In_Progress-success?style=flat-square)

## 👋 关于这个项目

如果给计算机一堆数据，却不告诉它明确的规则，它能否自己发现规律？

一条直线为什么能够预测未来？一棵决策树如何作出选择？一群并不完美的模型为什么能够组成一个强大的模型？又为什么在高维空间中，一些看似简单的数学结构会变得如此复杂？

这些问题构成了机器学习的起点。

这是一本正在持续编写的中文机器学习学习笔记。从统计学视角出发，以数学为骨架、算法为主线、图像为辅助，尝试将那些看似抽象的公式转化为可以理解的思想。

这里不满足于知道算法怎么用，更希望弄清楚算法为什么有效。

**[📖 在线阅读 PDF](main.pdf) · [⬇️ 下载 PDF](https://raw.githubusercontent.com/qssedalto/Machine-Learning/main/main.pdf) · [📝 LaTeX 源码](main.tex)**

## 💡 用一个公式理解机器学习

许多监督学习算法，都可以从下面这个优化问题出发：

$$
\hat f=\arg\min_{f\in\mathcal F}
\left[
\frac{1}{n}\sum_{i=1}^{n}L(y_i,f(x_i))
+\lambda\Omega(f)
\right]
$$

- $\mathcal F$：我们允许模型拥有怎样的表达能力？
- $L$：我们如何定义一次错误？
- $\Omega(f)$：我们如何约束模型的复杂程度？
- $\lambda$：我们愿意在拟合数据与控制复杂度之间作出怎样的权衡？

改变模型空间、损失函数、约束条件与求解方式，便可以得到许多不同的学习算法。

机器学习并不是一堆毫无关联的公式，而是一系列围绕数据、优化与泛化展开的数学思想。

## 🧭 学习路线

### 第一部分 · 从数据到模型

| 章节 | 主题 | 我们试图回答的问题 |
|---|---|---|
| 01 | [机器学习基础](chapters/foundations.tex) | 机器究竟在学习什么？ |
| 02 | [线性回归与最小二乘](chapters/least_squares.tex) | 怎样找到最适合数据的直线？ |
| 03 | [梯度下降法](chapters/gradient_methods.tex) | 如何沿着梯度走向最优解？ |
| 04 | [逻辑回归](chapters/logistic_regression.tex) | 如何让线性模型预测类别概率？ |
| 05 | [模型评价](chapters/generalization.tex) | 考试满分的模型，为什么可能不会做新题？ |
| 06 | [正则化](chapters/regularization.tex) | 为什么适当地限制模型，反而可能让它更强？ |

### 第二部分 · 树与集成学习

| 章节 | 主题 | 我们试图回答的问题 |
|---|---|---|
| 07 | [决策树](chapters/decision_trees.tex) | 如何利用信息一步步作出决策？ |
| 08 | [Bagging 与随机森林](chapters/random_forest.tex) | 为什么一片森林可能比一棵树更可靠？ |
| 09 | [AdaBoost](chapters/adaboost.tex) | 如何让一群弱学习器组成强学习器？ |

### 第三部分 · 支持向量机与优化

| 章节 | 主题 | 我们试图回答的问题 |
|---|---|---|
| 10 | [支持向量机](chapters/support_vector_machines.tex) | 为什么分类边界需要尽可能大的间隔？ |
| 11 | [对偶问题与 KKT 条件](chapters/svm_duality.tex) | 为什么换一个角度，优化问题可能更容易求解？ |
| 12 | [软间隔与核函数](chapters/soft_margin_kernels.tex) | 当直线无法分开数据时，数学还能做什么？ |

### 第四部分 · 聚类与近邻学习

| 章节 | 主题 | 我们试图回答的问题 |
|---|---|---|
| 13 | [无监督学习与 K-means](chapters/kmeans.tex) | 没有标准答案，机器如何发现数据结构？ |
| 14 | [K-means 的统计解释与模型评价](chapters/kmeans_evaluation.tex) | 如何判断发现的群体是否具有意义？ |
| 15 | [K 近邻算法与距离度量](chapters/knn.tex) | 如果不估计全局参数，仅凭邻居能否完成预测？ |

### 第五部分 · Python 编程实践

| 章节 | 主题 | 程序 |
|---|---|---|
| 16 | [猫狗图像分类实验](chapters/cats_dogs_experiment.tex) | [完整实验代码与运行说明](code/robustness/cats_dogs/DEEP.md) |

*To be continued...*

## 📐 让数学变得可见

有些公式需要推导，有些公式则值得亲眼看见。

本项目使用 MATLAB 科研绘图与 Python 数值实验，将抽象的数学关系转化为直观的几何图像，例如：

- 梯度下降在损失函数曲面上的迭代轨迹；
- 偏差与方差之间的权衡；
- 正则化约束的几何意义；
- 支持向量机的最大间隔与分类边界；
- 拉格朗日对偶问题中的最优下界；
- 不同距离度量对应的几何空间；
- 聚类与近邻算法的空间结构。

数学公式负责解释原理，图像负责建立直觉，数值实验负责检验理解。

**看见数学，而不仅仅是阅读数学。**

## 🔬 不止于一份 PDF

本仓库将教材正文、数学公式、绘图程序与数值实验共同纳入版本管理。

| 技术 | 用途 |
|---|---|
| XeLaTeX | 中文学术文档与数学公式排版 |
| Biber | 参考文献与引用管理 |
| MATLAB | 科研绘图、模型分析与数值优化 |
| Python | 可复现的数值实验 |
| GitHub Actions | 自动检查、绘图、编译与构建产物发布 |

部分 MATLAB 图像提供矢量 PDF、可编辑 FIG 文件及对应的数值结果，以便进一步研究和复现。

## 🗂️ 项目结构

```text
Machine-Learning/
├── main.tex           # 教材主文件
├── main.pdf           # 编译后的教材
├── chapters/          # 各章节正文
├── config/            # 全局排版与宏包配置
├── appendices/        # 数学符号与修订记录
├── figures/           # 科研图像
├── code/
│   └── matlab/        # MATLAB 绘图程序
├── references.bib     # 参考文献
├── requirements.txt   # Python 实验依赖
└── .github/workflows/ # 自动化构建
```

## ⚙️ 自己动手编译

获取项目源码：

```bash
git clone https://github.com/qssedalto/Machine-Learning.git
cd Machine-Learning
```

使用 XeLaTeX 与 Biber 编译：

```bash
latexmk -xelatex -interaction=nonstopmode -file-line-error main.tex
```

使用 MATLAB 运行科研绘图程序：

```matlab
run('code/matlab/run_all_figures.m')
```

如果只想阅读教材，不需要安装任何开发环境，直接打开 [main.pdf](main.pdf) 即可。

也可以通过 [GitHub Actions](https://github.com/qssedalto/Machine-Learning/actions) 查看自动化构建状态。

PDF 可能暂时落后于最新源码，以仓库实际构建结果为准。

## 📚 关于学习

学习机器学习，不应当止步于记住算法的名字、调用现成的函数，或者获得一个漂亮的准确率。

更重要的是理解：

模型在怎样的假设下成立？优化过程在寻找什么？训练结果为什么能够泛化？当数据不再满足假设时，模型又会发生什么？

公式可以忘记，代码可以查阅，但理解应当留下。

本项目并非一部已经完成的教材，而是一份不断修订、不断扩展的学习记录。随着学习深入，已有章节也会被重新审视和完善。

如果你发现数学推导、概念表述、代码或图像中的问题，欢迎通过 [Issues](https://github.com/qssedalto/Machine-Learning/issues) 或 [Pull Requests](https://github.com/qssedalto/Machine-Learning/pulls) 提出。

---

**Learning never converges.**

*学习没有最终的收敛点。*

如果这个项目恰好帮助你理解了某个曾经困扰你的数学问题，欢迎留下一个 ⭐。
