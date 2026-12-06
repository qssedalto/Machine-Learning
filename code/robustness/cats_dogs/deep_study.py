import numpy as np
from types import SimpleNamespace
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import roc_auc_score
from deep_features import extract_features, VIEWS
from image_data import CORRUPTIONS, EXTRA
from training_data import prepare
from robust_model import solve, critical_radius
from evaluation import metrics, accuracy, bootstrap_means, sign

FAMILIES = ("CNN SVM", "CNN ellipsoid",
            "CNN augmented", "CNN augmented ellipsoid")

PAIRS = ((FAMILIES[1], FAMILIES[0]),
         (FAMILIES[2], FAMILIES[0]),
         (FAMILIES[3], FAMILIES[2]))


def configs(C_values, alpha_values):
    for C in C_values:
        yield FAMILIES[0], C, 0.
        yield FAMILIES[2], C, 0.
        for alpha in alpha_values:
            yield FAMILIES[1], C, alpha
            yield FAMILIES[3], C, alpha


def fit(cfg, prep, y, solver="COPT"):
    family, C, alpha = cfg
    X, aug, _, A, *_ = prep

    if "augmented" in family:
        X = np.concatenate([X, aug])  # 合并原始样本和增强样本
        y = np.tile(y, 2)

    A = A if alpha else None
    crit = critical_radius(X, y, A)  # 计算理论临界半径
    return solve(X, y, C, alpha * crit, solver, A)


def evaluate(scores, y, seed=42, bootstrap=2000):
    results, overall, pairs, correct = [], [], [], {}

    for family, views in scores.items():
        acc = {}
        for k, s in views.items():
            pred = sign(s)
            m = metrics(y, pred)
            acc[k] = m["balanced_accuracy"]
            correct[family, k] = pred == y
            results.append(dict(model=family, condition=k,
                                **m, roc_auc=roc_auc_score(y, s)))

        overall.append(dict(model=family, clean=acc["clean"],
            medium_mean=np.mean([acc[k] for k in CORRUPTIONS]),
            extra_mean=np.mean([acc[k] for k in EXTRA]),
            worst_condition=min(acc.values())))

    for family, baseline in PAIRS:
        for group, keys in (("clean", ("clean",)),
                            ("medium", CORRUPTIONS), ("extra", EXTRA)):
            delta = np.mean([correct[family, k].astype(float)
                - correct[baseline, k].astype(float) for k in keys], axis=0)
            point = np.mean([delta[y == c].mean() for c in (-1, 1)])
            lo, hi = bootstrap_means(delta, y, bootstrap, seed)  # 配对置信区间
            pairs.append(dict(model=family, baseline=baseline,
                group=group, difference=point, ci_low=lo, ci_high=hi))

    return results, overall, pairs


def main(images, y):
    args = SimpleNamespace(seed=42, components=80)
    C_values = [1, 10, 100]
    alpha_values = [.025, .1, .25]
    tolerance = .02  # 原图平衡准确率允许下降2个百分点

    y = np.asarray(y)
    raw = extract_features(images, VIEWS)
    tr, te = train_test_split(np.arange(len(y)), test_size=.2,
                              stratify=y, random_state=args.seed)

    jobs = list(configs(C_values, alpha_values))
    cv = StratifiedKFold(5, shuffle=True, random_state=args.seed)
    rows = []

    for a, b in cv.split(tr, y[tr]):
        prep = prepare(raw, tr[a], tr[b], args)  # 仅在训练折拟合预处理
        for cfg in jobs:
            w, bias, info = fit(cfg, prep, y[tr[a]])
            scores = {k: v @ w + bias for k, v in prep[2].items()}
            acc = {k: accuracy(y[tr[b]], s) for k, s in scores.items()}
            rows.append(dict(cfg=cfg, **acc,
                degenerate=info["degenerate"] or
                len(np.unique(sign(scores["clean"]))) < 2))

    summaries = []
    for cfg in jobs:
        rr = [r for r in rows if r["cfg"] == cfg]
        acc = {k: np.mean([r[k] for r in rr]) for k in VIEWS}
        summaries.append(dict(cfg=cfg, **acc,
            medium_mean=np.mean([acc[k] for k in CORRUPTIONS]),
            worst_medium=min(acc[k] for k in CORRUPTIONS),
            valid=not any(r["degenerate"] for r in rr)))

    chosen = {}
    for family in FAMILIES:
        pool = [r for r in summaries if r["cfg"][0] == family and r["valid"]]

        if family == FAMILIES[0]:
            eligible = pool
            key = lambda r: (r["clean"], r["medium_mean"])
        else:
            eligible = [r for r in pool if r["clean"] >=
                        chosen[FAMILIES[0]]["clean"] - tolerance]
            key = lambda r: (r["worst_medium"], r["medium_mean"], r["clean"])

        chosen[family] = dict(max(eligible or pool, key=key),
                              clean_constraint_met=bool(eligible))

    prep = prepare(raw, tr, te, args)  # 使用完整训练集拟合最终模型
    _, _, views, _, pca, scaler, transform = prep
    weights, biases = [], []

    for r in chosen.values():
        w, b, _ = fit(r["cfg"], prep, y[tr])
        weights.append(w)
        biases.append(b)

    model = dict(names=list(chosen), weights=np.stack(weights),
                 biases=np.asarray(biases), pca_mean=pca.mean_,
                 components=pca.components_, scaler_mean=scaler.mean_,
                 scaler_scale=scaler.scale_)  # 冻结训练完成的模型参数

    extra = extract_features([images[i] for i in te], EXTRA)
    views.update({k: transform(v) for k, v in extra.items()})

    scores = {family: {k: v @ w + b for k, v in views.items()}
              for family, w, b in zip(chosen, weights, biases)}

    return model, chosen, evaluate(scores, y[te])
