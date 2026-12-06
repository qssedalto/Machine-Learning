import cvxpy as cp  # 凸优化建模库
import numpy as np


def class_weights(y):
    y = np.asarray(y)
    return np.where(y == 1, 0.5 / np.sum(y == 1),
                    0.5 / np.sum(y == -1))  # 使两个类别的总权重均为0.5


def critical_radius(X, y, A=None):
    mu = X.T @ (class_weights(y) * y)  # 两类特征均值之差的一半
    return np.linalg.norm(mu if A is None else np.linalg.solve(A, mu))


def uncertainty_shape(shifts, shrinkage=0.1):
    S = sum(D.T @ D / len(D) for D in shifts) / len(shifts)  # 扰动二阶矩矩阵
    d = S.shape[0]
    scale = np.trace(S) / d  # 计算归一化尺度
    if scale <= 1e-12:
        return np.eye(d)

    eigen, V = np.linalg.eigh(
        (1 - shrinkage) * S / scale + shrinkage * np.eye(d)
    )  # 收缩正则化与特征值分解
    return (V * np.sqrt(np.maximum(eigen, shrinkage))) @ V.T


def solve(X, y, C, rho, solver="COPT", A=None):
    n, d = X.shape
    w = cp.Variable(d)  # 权重向量
    b = cp.Variable()  # 偏置
    xi = cp.Variable(n, nonneg=True)  # 非负松弛变量

    norm = cp.norm(w if A is None else A.T @ w, 2)  # 鲁棒方向范数
    margin = cp.multiply(y, X @ w + b)  # 分类函数间隔

    objective = cp.Minimize(
        0.5 * cp.sum_squares(w) + C * (class_weights(y) @ xi)
    )  # 最小化正则化项与加权松弛损失

    constraints = [margin >= 1 - xi + rho * norm]  # 鲁棒间隔约束
    p = cp.Problem(objective, constraints)
    p.solve(solver=solver)  # 调用COPT求解

    if p.status != cp.OPTIMAL:
        raise RuntimeError(p.status)

    wv, bv = np.asarray(w.value).ravel(), float(b.value)
    return wv, bv, dict(degenerate=np.linalg.norm(wv) <= 1e-6)
