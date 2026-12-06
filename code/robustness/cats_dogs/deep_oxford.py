import numpy as np
from sklearn.metrics import roc_auc_score
from deep_features import extract_features, VIEWS
from image_data import CORRUPTIONS, EXTRA
from evaluation import sign, metrics, bootstrap_means

PAIRS = (
    ("CNN ellipsoid", "CNN SVM"),
    ("CNN augmented", "CNN SVM"),
    ("CNN augmented ellipsoid", "CNN augmented")
)


def evaluate_oxford(images, y, model):
    y = np.asarray(y)
    raw = extract_features(images, (*VIEWS, *EXTRA))  # 提取所有扰动条件下的 CNN 特征

    features = {
        k: ((v - model["pca_mean"]) @ model["components"].T
            - model["scaler_mean"]) / model["scaler_scale"]
        for k, v in raw.items()
    }  # 使用训练阶段的 PCA 和标准化参数

    scores, results, overall, correct = {}, [], [], {}

    for family, w, b in zip(model["names"], model["weights"], model["biases"]):
        scores[family] = {k: X @ w + b for k, X in features.items()}  # 使用冻结的 SVM 模型预测
        acc = {}

        for k, s in scores[family].items():
            pred = sign(s)  # 将分类得分转换为类别标签
            m = metrics(y, pred)  # 计算分类评价指标
            acc[k] = m["balanced_accuracy"]
            correct[family, k] = pred == y
            results.append(dict(model=family, condition=k,
                                **m, roc_auc=roc_auc_score(y, s)))

        overall.append(dict(
            model=family,
            clean=acc["clean"],
            medium_mean=np.mean([acc[k] for k in CORRUPTIONS]),
            extra_mean=np.mean([acc[k] for k in EXTRA]),
            worst_condition=min(acc.values())
        ))  # 汇总各扰动条件下的模型表现

    pairs = []
    for family, baseline in PAIRS:
        for group, keys in (("clean", ("clean",)),
                            ("medium", CORRUPTIONS), ("extra", EXTRA)):
            delta = np.mean([
                correct[family, k].astype(float) -
                correct[baseline, k].astype(float) for k in keys
            ], axis=0)  # 计算配对分类正确率差异

            point = np.mean([delta[y == c].mean() for c in (-1, 1)])
            lo, hi = bootstrap_means(delta, y, 2000, 42)  # 计算95%置信区间
            pairs.append(dict(model=family, baseline=baseline, group=group,
                              difference=point, ci_low=lo, ci_high=hi))

    return scores, results, overall, pairs
