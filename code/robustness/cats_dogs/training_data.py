import numpy as np
from sklearn.decomposition import PCA  # 主成分分析
from sklearn.preprocessing import StandardScaler  # 特征标准化
from image_data import CORRUPTIONS
from robust_model import uncertainty_shape


def prepare(raw, tr, va, args):
    pca = PCA(n_components=min(args.components, len(tr)-1, raw["clean"].shape[1]),
              svd_solver="randomized", random_state=args.seed)
    X = pca.fit_transform(raw["clean"][tr])  # 仅使用训练集拟合PCA
    scaler = StandardScaler().fit(X)
    X = scaler.transform(X)  # 标准化训练特征

    def transform(z):
        return scaler.transform(pca.transform(z))

    views = {k: transform(v[va]) for k, v in raw.items()}  # 转换验证集特征

    cal = np.random.default_rng(args.seed).choice(tr, min(1500, len(tr)), replace=False)
    origin = transform(raw["clean"][cal])
    shifts = [transform(raw[k][cal]) - origin for k in CORRUPTIONS]  # 计算特征扰动
    pooled = uncertainty_shape(shifts, .1)  # 构造椭球形状矩阵

    order = np.random.default_rng(args.seed).permutation(len(tr))
    aug = np.empty_like(X)
    for j, k in enumerate(CORRUPTIONS):
        ii = order[j::len(CORRUPTIONS)]
        aug[ii] = transform(raw[k][tr[ii]])  # 构造数据增强样本

    return X, aug, views, pooled, pca, scaler, transform
