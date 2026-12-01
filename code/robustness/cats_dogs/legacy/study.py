"""Exploratory Kaggle SVM study: fit on training folds, compare on common images."""
import argparse
import csv
import json
from pathlib import Path

import cvxpy as cp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.kernel_approximation import Nystroem
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from scipy.stats import binomtest
from tqdm import tqdm

from experiment import features, metrics, write_csv
from kaggle_data import load_kaggle
from fused_features import fused_features, VERSION, DIMENSION, CORRUPTIONS
from robust_model import critical_radius, uncertainty_shape, solve

FAMILIES = {
    "HOG SVM": ("hog", "linear"),
    "Fusion SVM": ("fusion", "linear"),
    "Adaptive SVM": ("fusion", "sphere"),
    "Ellipsoid SVM": ("fusion", "ellipsoid"),
    "Nystrom SVM": ("kernel", "linear"),
    "Nystrom robust SVM": ("kernel", "sphere"),
}
BASELINE = {"Adaptive SVM": "Fusion SVM", "Ellipsoid SVM": "Fusion SVM",
            "Nystrom robust SVM": "Nystrom SVM"}


def sign(scores):
    return np.where(scores >= 0, 1, -1)


def representation(raw, train, target, dimension, seed):
    pca = PCA(n_components=min(dimension, raw["clean"].shape[1], len(train)-1),
              svd_solver="randomized", random_state=seed)
    Z = pca.fit_transform(raw["clean"][train])
    scaler = StandardScaler().fit(Z)
    def transform(x):
        return scaler.transform(pca.transform(x))
    return scaler.transform(Z), {k: transform(v[target]) for k,v in raw.items()}, transform


def prepare(data, train, target, args):
    result = {}
    for key, dim in (("hog", 40), ("fusion", args.components)):
        result[key] = representation(data[key], train, target, dim, args.seed)
    X, views, transform = result["fusion"]
    gamma = 1.0 / X.shape[1]
    kernel = Nystroem(kernel="rbf", gamma=gamma,
                     n_components=min(args.kernel_components, len(train)), random_state=args.seed)
    K = kernel.fit_transform(X)
    ks = StandardScaler().fit(K)
    result["kernel"] = (ks.transform(K),
                        {k: ks.transform(kernel.transform(v)) for k,v in views.items()},
                        None)
    # Paired training-only image perturbations determine the ellipsoid.
    calibration = np.random.default_rng(args.seed).choice(train, min(1500, len(train)), replace=False)
    original = transform(data["fusion"]["clean"][calibration])
    A = uncertainty_shape([transform(data["fusion"][k][calibration]) - original for k in CORRUPTIONS])
    return result, A


def candidate_configs(family, args):
    _, kind = FAMILIES[family]
    for C in args.C:
        for alpha in ([0.0] if kind == "linear" else args.alpha):
            yield C, alpha


def fitted(family, config, prepared, A, y, solver):
    key, kind = FAMILIES[family]
    X, views, _ = prepared[key]
    shape = A if kind == "ellipsoid" else None
    C, alpha = config
    crit = critical_radius(X, y, shape)
    rho = alpha * crit
    w, b, info = solve(X, y, C, rho, solver, shape)
    return w, b, dict(info, critical_radius=crit, rho=rho, C=C, alpha=alpha,
                      feature_space=key, uncertainty_set=kind)


def evaluate(views, y, w, b):
    scores = {k: v @ w + b for k,v in views.items()}
    acc = {k: float(balanced_accuracy_score(y, sign(s))) for k,s in scores.items()}
    return scores, acc


def select(rows, tolerance):
    summaries = []
    for family in FAMILIES:
        configs = sorted({(r["C"], r["alpha"]) for r in rows if r["family"] == family})
        for C, alpha in configs:
            rr = [r for r in rows if r["family"] == family and r["C"] == C and r["alpha"] == alpha]
            summaries.append(dict(family=family, C=C, alpha=alpha,
                                  clean_mean=float(np.mean([r["clean"] for r in rr])),
                                  corrupted_mean=float(np.mean([r["corrupted_mean"] for r in rr])),
                                  clean_sd=float(np.std([r["clean"] for r in rr], ddof=1)),
                                  valid=not any(r["degenerate"] for r in rr)))
    chosen = {}
    for family in FAMILIES:
        pool = [r for r in summaries if r["family"] == family and r["valid"]]
        if not pool:
            raise RuntimeError(f"No nondegenerate validation candidate: {family}")
        if family not in BASELINE:
            best = max(pool, key=lambda r:(r["clean_mean"], r["corrupted_mean"], -r["C"]))
            chosen[family] = dict(best, clean_constraint_met=True)
        else:
            cutoff = chosen[BASELINE[family]]["clean_mean"] - tolerance
            eligible = [r for r in pool if r["clean_mean"] >= cutoff]
            best = max(eligible or pool, key=lambda r:(r["corrupted_mean"], r["clean_mean"], -r["alpha"]))
            chosen[family] = dict(best, clean_constraint_met=bool(eligible))
    return summaries, chosen


def save_plot(fig, out, name):
    fig.savefig(out / (name + ".png"), dpi=180)
    fig.savefig(out / (name + ".pdf"))
    plt.close(fig)


def main():
    base = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kaggle-zip", type=Path, required=True)
    p.add_argument("--cache-dir", type=Path, default=base / "data" / "feature_cache")
    p.add_argument("--output", type=Path)
    p.add_argument("--per-class", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--components", type=int, default=80)
    p.add_argument("--kernel-components", type=int, default=128)
    p.add_argument("--C", type=float, nargs="+", default=[1, 10, 100])
    p.add_argument("--alpha", type=float, nargs="+", default=[0.1, 0.25, 0.5, 0.75])
    p.add_argument("--clean-tolerance", type=float, default=0.02)
    p.add_argument("--solver", type=str.upper, choices=["COPT", "CLARABEL"], default="COPT")
    args = p.parse_args()
    if (args.folds < 2 or args.components < 1 or args.kernel_components < 1
            or args.per_class < 0 or args.seed < 0
            or any(not np.isfinite(c) or c <= 0 for c in args.C)
            or any(not np.isfinite(a) or not 0 < a < 1 for a in args.alpha)
            or not 0 <= args.clean_tolerance <= 1):
        p.error("Invalid parameter")
    if args.solver not in cp.installed_solvers():
        p.error(f"{args.solver} is not installed")
    out = args.output or base / "results" / f"study_{args.solver.lower()}_{args.per_class or 'all'}_seed{args.seed}"
    if out.exists() and any(out.iterdir()):
        p.error(f"Output exists: {out}; use --output to preserve previous results")
    out.mkdir(parents=True, exist_ok=True)

    # Cache only deterministic per-image descriptors; all learned transforms are fold-local.
    data = {"hog": {}, "fusion": {}}
    canonical = None
    for kind, version, dim, extractor in (
        ("hog", "gray64-hog9-cell8-block2-v1", 1764, lambda src, c: features(src) if c is None else hog_corrupted(src, c)),
        ("fusion", VERSION, DIMENSION, fused_features),
    ):
        for c in (None, *CORRUPTIONS):
            suffix = "" if c is None else "-" + c + "-v1"
            X, y, names, skipped, digest = load_kaggle(
                args.kaggle_zip, args.cache_dir, args.per_class, args.seed,
                lambda src: extractor(src, c), feature_version=version + suffix, dimension=dim)
            if canonical is None:
                canonical = (y, names, digest)
            elif not (np.array_equal(y, canonical[0]) and np.array_equal(names, canonical[1]) and digest == canonical[2]):
                raise RuntimeError("Feature variants disagree on readable samples; align the archives first")
            data[kind][c or "clean"] = X
    y, names, digest = canonical
    train, test = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=args.seed)
    if min(np.sum(y[train] == -1), np.sum(y[train] == 1)) < args.folds:
        p.error("Not enough training samples for stratified CV")
    write_csv(out / "split.csv", [{"image": names[i], "label": int(y[i]), "split": s}
              for s, ii in (("train", train), ("test", test)) for i in ii])
    rows = []
    cv = StratifiedKFold(args.folds, shuffle=True, random_state=args.seed)
    jobs = [(family, cfg) for family in FAMILIES for cfg in candidate_configs(family, args)]
    for fold, (a, b) in enumerate(cv.split(train, y[train]), 1):
        tr, va = train[a], train[b]
        print(f"Fold {fold}/{args.folds}: fitting training-only representations", flush=True)
        prepared, A = prepare(data, tr, va, args)
        for family, cfg in tqdm(jobs, desc=f"CV fold {fold}", unit="solve"):
            w, bias, info = fitted(family, cfg, prepared, A, y[tr], args.solver)
            views = prepared[FAMILIES[family][0]][1]
            scores, acc = evaluate(views, y[va], w, bias)
            rows.append(dict(fold=fold, family=family, **info, **acc,
                        degenerate_predictions=bool(len(np.unique(sign(scores["clean"]))) < 2),
                        corrupted_mean=float(np.mean([acc[k] for k in CORRUPTIONS]))))
        write_csv(out / "validation_folds.csv", rows)
    # Reject both numerically zero weights and constant validation predictions.
    for r in rows:
        r["degenerate"] = r["degenerate"] or r["degenerate_predictions"]
    summary, chosen = select(rows, args.clean_tolerance)
    write_csv(out / "validation_summary.csv", summary)
    (out / "selected.json").write_text(json.dumps(chosen, indent=2))
    print("Refitting selected configurations on the entire training split", flush=True)
    prepared, A = prepare(data, train, test, args)
    clean, corruption, certificate, prediction, info_all, pairwise = [], [], [], [], {}, []
    correct = {}
    fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True)
    fig_cm, axes = plt.subplots(2, 3, figsize=(12, 7), constrained_layout=True)
    for axis, (family, sel) in zip(axes.flat, chosen.items()):
        w, bias, info = fitted(family, (sel["C"], sel["alpha"]), prepared, A, y[train], args.solver)
        key, kind = FAMILIES[family]
        views = prepared[key][1]
        scores, acc = evaluate(views, y[test], w, bias)
        pred = sign(scores["clean"])
        cm = confusion_matrix(y[test], pred, labels=[-1, 1])
        clean.append(dict(model=family, **metrics(y[test], pred),
                          roc_auc=float(roc_auc_score(y[test], scores["clean"])),
                          specificity=float(cm[0,0]/cm[0].sum()),
                          cat_as_cat=int(cm[0,0]), cat_as_dog=int(cm[0,1]),
                          dog_as_cat=int(cm[1,0]), dog_as_dog=int(cm[1,1]),
                          **info, constant_prediction=bool(len(np.unique(pred)) < 2)))
        info_all[family] = info
        correct[family] = pred == y[test]
        for c, s in scores.items():
            pc = sign(s)
            corruption.append(dict(model=family, corruption=c, **metrics(y[test], pc),
                                   roc_auc=float(roc_auc_score(y[test], s))))
            prediction.extend(dict(model=family, corruption=c, image=names[i], actual=int(y[i]),
                                   prediction=int(v), decision_score=float(q))
                              for i,v,q in zip(test,pc,s))
        # Common Euclidean balls ONLY within a fixed representation; not cross-space certificates.
        for radius in (0, .025, .05, .1, .2, .3, .5, 1, 2):
            certificate.append(dict(model=family, feature_space=key, radius=radius,
                                    certified_accuracy=float(np.mean(y[test]*scores["clean"] > radius*np.linalg.norm(w)))))
        fpr,tpr,_ = roc_curve(y[test], scores["clean"])
        ax.plot(fpr,tpr,label=f"{family} ({clean[-1]['roc_auc']:.3f})")
        axis.imshow(cm,cmap="Blues")
        for i in range(2):
            for j in range(2):
                axis.text(j,i,str(cm[i,j]),ha="center",va="center",
                          color="white" if cm[i,j] > cm.max()/2 else "black")
        axis.set(title=family, xticks=[0,1], yticks=[0,1], xticklabels=["Cat","Dog"],
                 yticklabels=["Cat","Dog"], xlabel="Predicted", ylabel="Actual")
    for family, baseline in BASELINE.items():
        a,b = correct[family], correct[baseline]
        wins, losses = int(np.sum(a & ~b)), int(np.sum(~a & b))
        pairwise.append(dict(model=family, baseline=baseline, wins=wins, losses=losses,
                             accuracy_difference=float(a.mean()-b.mean()),
                             mcnemar_p=float(binomtest(wins, wins+losses, .5).pvalue) if wins+losses else 1.0))
    for filename, values in (("clean_metrics",clean), ("image_robustness",corruption),
                              ("predictions",prediction), ("feature_certificates",certificate),
                              ("paired_clean_comparison",pairwise)):
        write_csv(out / (filename+".csv"),values)
    ax.plot([0,1],[0,1],"--",color="gray")
    ax.set(xlabel="False positive rate",ylabel="True positive rate")
    ax.legend(fontsize=8)
    save_plot(fig,out,"roc")
    save_plot(fig_cm,out,"confusion_matrices")
    fig,ax=plt.subplots(figsize=(10,5),constrained_layout=True)
    for family in FAMILIES:
        rr=[r for r in corruption if r["model"]==family]
        ax.plot([r["corruption"] for r in rr],[r["balanced_accuracy"] for r in rr],"o-",label=family)
    ax.set(ylabel="Balanced accuracy",ylim=(0,1))
    ax.legend(fontsize=8)
    save_plot(fig,out,"image_robustness")
    fig,axes=plt.subplots(1,3,figsize=(13,4),constrained_layout=True,sharey=True)
    for ax, family in zip(axes,BASELINE):
        rr=[r for r in summary if r["family"]==family]
        for C in sorted(set(args.C)):
            r=sorted([x for x in rr if x["C"]==C],key=lambda x:x["alpha"])
            ax.plot([x["alpha"] for x in r],[x["corrupted_mean"] for x in r],"o-",label=f"C={C}")
        ax.set(title=family,xlabel="Fraction of critical radius",ylim=(0,1))
        ax.legend(fontsize=8)
    axes[0].set_ylabel("CV mean corrupted balanced accuracy")
    save_plot(fig,out,"validation_sensitivity")
    (out/"metadata.json").write_text(json.dumps(dict(dataset="Kaggle Dogs vs. Cats",
        source_sha256=digest,seed=args.seed,folds=args.folds,n_train=len(train),n_test=len(test),
        components=args.components,kernel_components=args.kernel_components,
        C=args.C,alpha=args.alpha,clean_tolerance=args.clean_tolerance,solver=args.solver,
        exploratory=True,models=info_all),indent=2))
    print(json.dumps(clean,indent=2))
    print(f"Results: {out.resolve()}")


def hog_corrupted(source, corruption):
    from fused_features import corrupted_image
    from io import BytesIO
    im = corrupted_image(source, corruption)
    buffer = BytesIO()
    im.save(buffer, format="PNG")
    buffer.seek(0)
    return features(buffer)


if __name__ == "__main__":
    main()
