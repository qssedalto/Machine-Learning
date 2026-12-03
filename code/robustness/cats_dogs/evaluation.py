"""Classification metrics, paired confidence intervals and output files."""  # 模块说明：分类评价指标、配对置信区间及结果输出
import csv  # 导入 CSV 文件处理库
import matplotlib  # 导入 Matplotlib 绘图库
matplotlib.use("Agg")  # 设置非交互式 Agg 后端，便于直接保存图形
import matplotlib.pyplot as plt  # 导入 Matplotlib 绘图接口
import numpy as np  # 导入 NumPy 数值计算库
from sklearn.metrics import (  # 导入准确率、平衡准确率、精确率、召回率及 F1 指标
    accuracy_score, balanced_accuracy_score, precision_score,
    recall_score, f1_score,
)


def sign(scores):  # 定义分类得分到二分类标签的转换函数
    return np.where(scores >= 0, 1, -1)  # 得分大于等于零预测为狗（1），否则预测为猫（-1）


def metrics(y, pred):  # 定义分类指标计算函数，y 为真实标签，pred 为预测标签
    return {  # 返回总体准确率、平衡准确率、狗类精确率及召回率和宏平均 F1，零分母按配置处理
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "precision_dog": float(precision_score(y, pred, zero_division=0)),
        "recall_dog": float(recall_score(y, pred, zero_division=0)),
        "f1_macro": float(f1_score(y, pred, average="macro", zero_division=0)),
    }


def write_csv(path, rows):  # 定义 CSV 实验结果保存函数
    with path.open("w", newline="", encoding="utf-8") as f:  # 以 UTF-8 编码打开文件进行写入，避免额外空行
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))  # 根据第一条记录的字典键确定 CSV 表头
        writer.writeheader()  # 写入 CSV 表头
        writer.writerows(rows)  # 写入全部实验记录


def accuracy(y, s, threshold=0.):  # 定义指定分类阈值下的平衡准确率函数，默认阈值为零
    return float(balanced_accuracy_score(y, sign(s-threshold)))  # 根据阈值生成预测标签并计算平衡准确率


def bootstrap_means(delta, y, repeats, seed):  # 定义分层配对 Bootstrap 百分位置信区间计算函数
    # Resample images within class, retaining all paired conditions of each image.  # 在各类别内按图片重抽样，保留同一图片各条件的配对关系
    delta = np.asarray(delta)  # 将模型性能差异数据转换为 NumPy 数组
    rng = np.random.default_rng(seed)  # 使用指定种子初始化随机数生成器
    samples = np.empty(repeats)  # 预分配用于保存每次重抽样统计量的数组
    groups = [np.flatnonzero(y == v) for v in (-1,1)]  # 分别获取猫和狗的样本索引
    for j in range(repeats):  # 执行指定次数的 Bootstrap 重抽样
        samples[j] = np.mean([delta[rng.choice(g, len(g), replace=True)].mean() for g in groups])  # 在每个类别内等量有放回抽样，计算各类差异均值再等权平均
    return np.quantile(samples, [.025,.975]).tolist()  # 取 2.5% 和 97.5% 分位数构造 95% 百分位置信区间


def save_plot(fig, out, name):  # 定义实验图形保存函数
    fig.savefig(out / (name + ".png"), dpi=180)  # 将图形保存为 180 DPI 的 PNG 图片
    fig.savefig(out / (name + ".pdf"))  # 将图形保存为 PDF 文件
    plt.close(fig)  # 关闭图形对象以释放资源
