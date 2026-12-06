import numpy as np
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score,
    precision_score, recall_score, f1_score
)


def sign(scores):
    return np.where(scores >= 0, 1, -1)  # 将分类得分转换为类别标签


def metrics(y, pred):
    return {
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "precision_dog": precision_score(y, pred, zero_division=0),
        "recall_dog": recall_score(y, pred, zero_division=0),
        "f1_macro": f1_score(y, pred, average="macro", zero_division=0)
    }  # 计算五种分类评价指标


def accuracy(y, s, threshold=0.):
    return balanced_accuracy_score(y, sign(s - threshold))  # 平衡准确率


def bootstrap_means(delta, y, repeats=2000, seed=42):
    delta, y = np.asarray(delta), np.asarray(y)
    rng = np.random.default_rng(seed)
    samples = np.empty(repeats)
    groups = [np.flatnonzero(y == c) for c in (-1, 1)]  # 按类别分组

    for j in range(repeats):
        samples[j] = np.mean([
            delta[rng.choice(g, len(g), replace=True)].mean()
            for g in groups
        ])  # 分层有放回抽样，计算等权平均差异

    return np.quantile(samples, [.025, .975]).tolist()  # 95%置信区间
