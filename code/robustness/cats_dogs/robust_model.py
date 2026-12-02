"""Balanced robust hinge-loss minimization using a conic solver."""  # 模块说明：使用锥优化求解类别平衡的鲁棒 SVM
from time import perf_counter  # 导入高精度计时函数
import cvxpy as cp  # 导入凸优化建模库
import numpy as np  # 导入 NumPy，用于矩阵和向量运算


def class_weights(y):  # 定义类别平衡权重函数，y 为样本标签
    y = np.asarray(y)  # 将标签转换为 NumPy 数组
    if not np.array_equal(np.unique(y), [-1, 1]):  # 检查标签是否恰好包含 -1 和 1 两类
        raise ValueError("Both binary classes are required")  # 缺少类别或存在非法标签时抛出异常
    return np.where(y == 1, 0.5 / np.sum(y == 1), 0.5 / np.sum(y == -1))  # 按类别样本数分配权重，使每类总权重为 0.5


def critical_radius(X, y, A=None):  # 定义鲁棒半径临界值计算函数，A 为形状矩阵
    # With balanced class weights, zero weights are optimal at and above this radius.  # 类别平衡时，半径达到或超过临界值会使最优权重为零
    mu = X.T @ (class_weights(y) * y)  # 计算两类特征均值之差的一半（正类减负类）
    return float(np.linalg.norm(mu if A is None else np.linalg.solve(A, mu)))  # 计算临界半径 ||A⁻¹μ||₂；无 A 时使用 ||μ||₂


def uncertainty_shape(shifts, shrinkage=0.1):  # 根据特征扰动构造不确定集形状，默认收缩系数为 0.1
    if not 0 < shrinkage <= 1:  # 检查收缩系数是否位于 (0, 1] 内
        raise ValueError('shrinkage must be in (0, 1]')  # 收缩系数不合法时抛出异常
    # Full-rank regularized second moment of paired feature changes, not a coverage estimate.  # 计算满秩正则化扰动二阶矩，而非概率覆盖率
    S = sum(D.T @ D / len(D) for D in shifts) / len(shifts)  # 对各类扰动的未中心化二阶矩矩阵取平均
    d = S.shape[0]  # 获取特征维度 d
    scale = float(np.trace(S) / d)  # 计算二阶矩矩阵的平均特征值，用于归一化
    if scale <= 1e-12:  # 判断归一化尺度是否接近零
        return np.eye(d)  # 返回单位矩阵以避免除零，此时采用球形不确定集
    eigen, V = np.linalg.eigh((1 - shrinkage) * S / scale + shrinkage * np.eye(d))  # 对归一化二阶矩进行收缩正则化及特征值分解
    return (V * np.sqrt(np.maximum(eigen, shrinkage))) @ V.T  # 对特征值开方并重构矩阵，得到形状矩阵 A


def solve(X, y, C, rho, solver, A=None):  # 定义鲁棒 SVM 求解函数，C 为惩罚系数，rho 为扰动半径
    n, d = X.shape  # 读取样本数量 n 与特征维度 d
    w = cp.Variable(d)  # 定义 d 维权重决策变量 w
    b = cp.Variable()  # 定义标量偏置决策变量 b
    xi = cp.Variable(n, nonneg=True)  # 为每个样本定义非负松弛变量 ξ
    norm = cp.norm(w if A is None else A.T @ w, 2)  # 构造鲁棒范数 ||Aᵀw||₂；无 A 时使用 ||w||₂
    margin = cp.multiply(y, X @ w + b)  # 逐元素计算各样本的函数间隔 yᵢ(wᵀxᵢ+b)
    p = cp.Problem(cp.Minimize(0.5 * cp.sum_squares(w) + C * (class_weights(y) @ xi)),  # 建立目标函数：权重平方范数的一半加上加权松弛损失
                   [margin >= 1 - xi + rho * norm])  # 添加鲁棒间隔约束，rho=0 时恢复普通软间隔 SVM
    start = perf_counter()  # 记录求解开始时间
    p.solve(solver=solver)  # 调用指定求解器（如 COPT）求解优化模型
    elapsed = perf_counter() - start  # 计算求解耗时（秒，含建模转换等开销）
    if p.status != cp.OPTIMAL:  # 检查求解状态是否为 optimal
        raise RuntimeError(f"{solver}: {p.status}")  # 未达到要求的求解状态时抛出异常
    wv, bv = np.asarray(w.value).ravel(), float(b.value)  # 提取求解所得权重向量和标量偏置
    wn = float(np.linalg.norm(wv))  # 计算权重向量的二范数
    penalty = float(np.linalg.norm(wv if A is None else A.T @ wv))  # 计算最优权重对应的鲁棒方向范数
    residual = max(0.0, float(np.max(1 - xi.value + rho * penalty - y * (X @ wv + bv))))  # 计算所有样本的最大正向间隔约束违反量
    if not np.isfinite(residual) or residual > 1e-5:  # 检查违反量是否非有限或超过 10⁻⁵
        raise RuntimeError(f"Margin residual {residual}")  # 间隔约束检查不通过时抛出异常
    return wv, bv, dict(objective=float(p.value), weight_norm=wn, uncertainty_norm=penalty,  # 返回模型参数，并记录目标值、权重范数和鲁棒范数
                        margin_violation=residual, seconds=elapsed, status=p.status,  # 记录最大间隔违反量、求解时间和求解状态
                        degenerate=wn <= 1e-6)  # 权重范数不超过 10⁻⁶ 时标记模型退化
