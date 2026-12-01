"""Balanced robust hinge-loss minimization using a conic solver."""
from time import perf_counter
import cvxpy as cp
import numpy as np


def class_weights(y):
    y = np.asarray(y)
    if not np.array_equal(np.unique(y), [-1, 1]):
        raise ValueError("Both binary classes are required")
    return np.where(y == 1, 0.5 / np.sum(y == 1), 0.5 / np.sum(y == -1))


def critical_radius(X, y, A=None):
    # With balanced class weights, zero weights are optimal at and above this radius.
    mu = X.T @ (class_weights(y) * y)
    return float(np.linalg.norm(mu if A is None else np.linalg.solve(A, mu)))


def uncertainty_shape(shifts, shrinkage=0.1):
    if not 0 < shrinkage <= 1:
        raise ValueError('shrinkage must be in (0, 1]')
    # Full-rank regularized second moment of paired feature changes, not a coverage estimate.
    S = sum(D.T @ D / len(D) for D in shifts) / len(shifts)
    d = S.shape[0]
    scale = float(np.trace(S) / d)
    if scale <= 1e-12:
        return np.eye(d)
    eigen, V = np.linalg.eigh((1 - shrinkage) * S / scale + shrinkage * np.eye(d))
    return (V * np.sqrt(np.maximum(eigen, shrinkage))) @ V.T


def solve(X, y, C, rho, solver, A=None):
    n, d = X.shape
    w = cp.Variable(d)
    b = cp.Variable()
    xi = cp.Variable(n, nonneg=True)
    norm = cp.norm(w if A is None else A.T @ w, 2)
    margin = cp.multiply(y, X @ w + b)
    p = cp.Problem(cp.Minimize(0.5 * cp.sum_squares(w) + C * (class_weights(y) @ xi)),
                   [margin >= 1 - xi + rho * norm])
    start = perf_counter()
    p.solve(solver=solver)
    elapsed = perf_counter() - start
    if p.status != cp.OPTIMAL:
        raise RuntimeError(f"{solver}: {p.status}")
    wv, bv = np.asarray(w.value).ravel(), float(b.value)
    wn = float(np.linalg.norm(wv))
    penalty = float(np.linalg.norm(wv if A is None else A.T @ wv))
    residual = max(0.0, float(np.max(1 - xi.value + rho * penalty - y * (X @ wv + bv))))
    if not np.isfinite(residual) or residual > 1e-5:
        raise RuntimeError(f"Margin residual {residual}")
    return wv, bv, dict(objective=float(p.value), weight_norm=wn, uncertainty_norm=penalty,
                        margin_violation=residual, seconds=elapsed, status=p.status,
                        degenerate=wn <= 1e-6)
