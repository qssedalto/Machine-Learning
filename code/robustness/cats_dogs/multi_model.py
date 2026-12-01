"""Robust SVM over a union of corruption-specific ellipsoids."""
import cvxpy as cp
import numpy as np
from time import perf_counter
from robust_model import class_weights, critical_radius


def solve_union(X, y, C, alpha, shapes, solver):
    # Each set has its own scale. These critical radii apply to individual sets,
    # not to their union; union degeneracy is detected separately.
    radii = [alpha * critical_radius(X, y, A) for A in shapes]
    n,d = X.shape
    w,b = cp.Variable(d),cp.Variable()
    xi,t = cp.Variable(n, nonneg=True),cp.Variable(nonneg=True)
    cons = [cp.multiply(y,X@w+b) >= 1-xi+t]
    cons += [t >= r*cp.norm(A.T@w,2) for A,r in zip(shapes,radii)]
    problem = cp.Problem(cp.Minimize(.5*cp.sum_squares(w)+C*(class_weights(y)@xi)),cons)
    start=perf_counter()
    problem.solve(solver=solver)
    elapsed=perf_counter()-start
    if problem.status != cp.OPTIMAL:
        raise RuntimeError(f"{solver}: {problem.status}")
    wv,bv=np.asarray(w.value).ravel(),float(b.value)
    penalty=max(r*np.linalg.norm(A.T@wv) for A,r in zip(shapes,radii))
    residual=max(0.,float(np.max(1-xi.value+penalty-y*(X@wv+bv))))
    if not np.isfinite(residual) or residual>1e-5:
        raise RuntimeError(f"Margin residual {residual}")
    return wv,bv,dict(status=problem.status,objective=float(problem.value),
        weight_norm=float(np.linalg.norm(wv)),seconds=elapsed,
        margin_violation=residual,degenerate=bool(np.linalg.norm(wv)<=1e-6),
        radii=[float(r) for r in radii])
