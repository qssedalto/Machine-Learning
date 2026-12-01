"""Cat/dog image classification with linear and robust SVM."""
import argparse
import csv
import json
from time import perf_counter
from pathlib import Path

import cvxpy as cp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from skimage.feature import hog
from tqdm import tqdm
from kaggle_data import load_kaggle
from sklearn.decomposition import PCA
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def features(path):
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("L")
        im = ImageOps.pad(im, (64, 64), method=Image.Resampling.LANCZOS)
        return hog(np.asarray(im), orientations=9, pixels_per_cell=(8, 8),
                   cells_per_block=(2, 2), block_norm="L2-Hys")


def load_data(root, per_class, seed):
    records = {}
    for line in (root / "annotations" / "list.txt").read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        name, _, species, _ = line.split()
        if species not in ("1", "2"):
            raise ValueError(f"Unknown species: {species}")
        records[name] = -1 if species == "1" else 1
    rng = np.random.default_rng(seed)
    X, y, names, skipped = [], [], [], []
    for label in (-1, 1):
        candidates = sorted(k for k, v in records.items() if v == label)
        count = 0
        for name in rng.permutation(candidates):
            try:
                x = features(root / "images" / (name + ".jpg"))
            except (OSError, ValueError, UnidentifiedImageError):
                skipped.append(str(name))
                continue
            X.append(x)
            y.append(label)
            names.append(str(name))
            count += 1
            if count == per_class:
                break
        if count != per_class:
            raise ValueError(f"Only {count} readable images for label {label}")
    return np.asarray(X), np.asarray(y), np.asarray(names), skipped


def fit_svm(X, y, C, rho, solver="CLARABEL", verbose=False):
    # min 1/2 ||w||^2 + C/n sum(xi)
    # y_i (w^T x_i + b) >= 1 - xi_i + rho ||w||_2
    n, d = X.shape
    w = cp.Variable(d)
    b = cp.Variable()
    xi = cp.Variable(n, nonneg=True)
    t = cp.Variable(nonneg=True)
    margin = cp.multiply(y, X @ w + b)
    problem = cp.Problem(
        cp.Minimize(0.5 * cp.sum_squares(w) + C * cp.sum(xi) / n),
        [margin >= 1 - xi + rho * t, cp.norm(w, 2) <= t],
    )
    start = perf_counter()
    problem.solve(solver=solver, verbose=verbose)
    elapsed = perf_counter() - start
    if problem.status != cp.OPTIMAL:
        raise RuntimeError(f"{solver} status: {problem.status}")
    weights = np.asarray(w.value).ravel()
    bias = float(b.value)
    residual = float(np.max(1 - xi.value + rho * np.linalg.norm(weights)
                            - y * (X @ weights + bias)))
    if not np.isfinite(residual) or residual > 1e-5:
        raise RuntimeError(f"Constraint residual: {residual}")
    return weights, bias, {
        "status": problem.status,
        "objective": float(problem.value),
        "weight_norm": float(np.linalg.norm(weights)),
        "max_margin_constraint_violation": max(0.0, residual),
        "solver": problem.solver_stats.solver_name,
        "wall_time_seconds": elapsed,
        "solver_time_seconds": problem.solver_stats.solve_time,
        "solver_iterations": problem.solver_stats.num_iters,
    }


def predict(X, w, b):
    return np.where(X @ w + b >= 0, 1, -1)


def metrics(y, pred):
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "precision_dog": float(precision_score(y, pred, zero_division=0)),
        "recall_dog": float(recall_score(y, pred, zero_division=0)),
        "f1_macro": float(f1_score(y, pred, average="macro", zero_division=0)),
    }


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(X, y, names, skipped, args):
    print(f"Splitting {len(y):,} samples (80/20)...", flush=True)
    idx_train, idx_test = train_test_split(
        np.arange(len(y)), test_size=0.2, random_state=args.seed, stratify=y
    )
    # Fit every data-dependent transformation on training images only.
    k = min(args.components, X.shape[1], len(idx_train) - 1)
    pca = PCA(n_components=k, random_state=args.seed, svd_solver="randomized")
    print(f"Fitting PCA: {X.shape[1]} -> {k} dimensions...", flush=True)
    train = pca.fit_transform(X[idx_train])
    test = pca.transform(X[idx_test])
    scaler = StandardScaler()
    train = scaler.fit_transform(train)
    test = scaler.transform(test)
    y_train, y_test = y[idx_train], y[idx_test]
    models = {}
    for name, rho in (("SVM", 0.0), ("Robust SVM", args.rho)):
        print(f"Solving {name} with {args.solver} (n={len(train):,}, rho={rho})...", flush=True)
        models[name] = fit_svm(train, y_train, args.C, rho, args.solver, args.verbose_solver)
    print("Evaluating held-out test data...", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    out = args.output
    split = [{"image": names[i], "species": "cat" if y[i] == -1 else "dog",
              "split": group}
             for group, idx in (("train", idx_train), ("test", idx_test))
             for i in idx]
    write_csv(out / "split.csv", split)
    radii = [0.0, 0.25, 0.5, 1.0, 2.0]
    rng = np.random.default_rng(args.seed + 1)
    # Identical perturbations for both models; sample uniformly from L2 balls.
    directions = rng.normal(size=(args.repeats, *test.shape))
    directions /= np.maximum(np.linalg.norm(directions, axis=2, keepdims=True), 1e-15)
    directions *= rng.random((args.repeats, len(test), 1)) ** (1 / k)
    rows, clean, predictions = [], [], []
    fig_roc, ax_roc = plt.subplots(figsize=(6, 5), constrained_layout=True)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6), constrained_layout=True)
    for ax, (name, (w, b, info)) in zip(axes, models.items()):
        pred = predict(test, w, b)
        cm = confusion_matrix(y_test, pred, labels=[-1, 1])
        score = test @ w + b
        auc = float(roc_auc_score(y_test, score))
        fpr, tpr, _ = roc_curve(y_test, score)
        ax_roc.plot(fpr, tpr, label=f"{name} (AUC={auc:.4f})")
        predictions.extend({"model": name, "image": names[i],
                            "actual": int(y[i]), "prediction": int(p),
                            "decision_score": float(v)}
                           for i, p, v in zip(idx_test, pred, score))
        clean.append({"model": name, **metrics(y_test, pred),
                      "roc_auc": auc,
                      "specificity": float(cm[0, 0] / cm[0].sum()),
                      "cat_as_cat": int(cm[0, 0]), "cat_as_dog": int(cm[0, 1]),
                      "dog_as_cat": int(cm[1, 0]), "dog_as_dog": int(cm[1, 1])})
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Cat", "Dog"],
               yticklabels=["Cat", "Dog"], xlabel="Predicted", ylabel="Actual",
               title=name)
        signed = y_test * (test @ w + b)
        norm = np.linalg.norm(w)
        for radius in tqdm(radii, desc=f"{name}: perturbations", unit="radius"):
            # Exact strict positive margin certificate for each feature-space ball.
            guaranteed = float(np.mean(signed > radius * norm))
            scores = [accuracy_score(y_test, predict(test + radius * delta, w, b))
                      for delta in directions]
            rows.append({"model": name, "radius": radius,
                         "random_accuracy_mean": float(np.mean(scores)),
                         "random_accuracy_sd": float(np.std(scores, ddof=1)),
                         "certified_accuracy": guaranteed})
    fig.savefig(out / "confusion_matrices.png", dpi=180)
    fig.savefig(out / "confusion_matrices.pdf")
    plt.close(fig)
    write_csv(out / "clean_metrics.csv", clean)
    write_csv(out / "robustness.csv", rows)
    write_csv(out / "predictions.csv", predictions)
    ax_roc.plot([0, 1], [0, 1], "--", color="gray")
    ax_roc.set(xlabel="False positive rate", ylabel="True positive rate", xlim=(0, 1), ylim=(0, 1.02))
    ax_roc.legend()
    fig_roc.savefig(out / "roc.png", dpi=180)
    fig_roc.savefig(out / "roc.pdf")
    plt.close(fig_roc)

    fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    for name in models:
        subset = [row for row in rows if row["model"] == name]
        x = [row["radius"] for row in subset]
        mean = [row["random_accuracy_mean"] for row in subset]
        sd = [row["random_accuracy_sd"] for row in subset]
        line, = ax.plot(x, mean, "o-", label=name + " random")
        ax.fill_between(x, np.maximum(0, np.subtract(mean, sd)),
                        np.minimum(1, np.add(mean, sd)), alpha=0.12,
                        color=line.get_color())
        ax.plot(x, [row["certified_accuracy"] for row in subset], "--",
                color=line.get_color(), label=name + " certified")
    ax.set(xlabel="L2 radius in standardized PCA space", ylabel="Accuracy",
           ylim=(0, 1.02))
    ax.legend()
    fig.savefig(out / "robustness.png", dpi=180)
    fig.savefig(out / "robustness.pdf")
    plt.close(fig)

    metadata = {
        "dataset": "synthetic smoke test" if args.smoke else ("Kaggle Dogs vs. Cats" if args.kaggle_zip else "Oxford-IIIT Pet"),
        "source_sha256": getattr(args, "source_sha256", None),
        "per_class_limit": args.per_class,
        "seed": args.seed, "C": args.C, "training_radius": args.rho,
        "requested_solver": args.solver, "cvxpy_version": cp.__version__,
        "input_dimension": int(X.shape[1]), "pca_dimension": k,
        "pca_explained_variance_ratio_sum": float(pca.explained_variance_ratio_.sum()),
        "n_train": len(idx_train), "n_test": len(idx_test),
        "train_class_counts": {str(v): int(np.sum(y_train == v)) for v in (-1, 1)},
        "test_class_counts": {str(v): int(np.sum(y_test == v)) for v in (-1, 1)},
        "repeats": args.repeats, "skipped_images": skipped,
        "models": {name: info for name, (_, _, info) in models.items()},
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(clean, indent=2))


def main():
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=base / "data")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--kaggle-zip", type=Path, help="Kaggle labeled train.zip; read without extracting")
    parser.add_argument("--cache-dir", type=Path, default=base / "data" / "feature_cache")
    parser.add_argument("--per-class", type=int, default=None,
                        help="Sample limit per class (Kaggle default: all; Oxford default: 800)")
    parser.add_argument("--components", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--C", type=float, default=10.0)
    parser.add_argument("--rho", type=float, default=0.5)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--solver", type=str.upper, choices=["CLARABEL", "COPT"],
                        default="CLARABEL")
    parser.add_argument("--verbose-solver", action="store_true")
    parser.add_argument("--smoke", action="store_true",
                        help="Use synthetic features for a solver/pipeline check only")
    args = parser.parse_args()
    if args.smoke and args.kaggle_zip:
        parser.error("--smoke and --kaggle-zip cannot be combined")
    if args.per_class is None:
        args.per_class = 0 if args.kaggle_zip else 800
    if ((args.per_class < 5 and not (args.kaggle_zip and args.per_class == 0)) or args.components < 1 or args.repeats < 2
            or not np.isfinite(args.C) or not np.isfinite(args.rho)
            or args.C <= 0 or args.rho < 0 or args.seed < 0):
        parser.error("Invalid sample count, components, repeats, C, rho or seed")
    if args.solver not in cp.installed_solvers():
        parser.error(f"{args.solver} is not installed. For COPT install coptpy "
                     "and configure a valid license if required.")
    if args.output is None:
        kind = "smoke" if args.smoke else ("kaggle" if args.kaggle_zip else "pets")
        if args.kaggle_zip and args.per_class:
            kind += f"_{args.per_class}_per_class"
        if args.solver != "CLARABEL":
            kind += "_" + args.solver.lower()
        args.output = base / "results" / kind
    if args.smoke:
        rng = np.random.default_rng(args.seed)
        y = np.repeat([-1, 1], 50)
        X = rng.normal(size=(len(y), 12))
        X[:, :3] += y[:, None] * 0.8
        names = np.array([f"synthetic_{i}" for i in range(len(y))])
        skipped = []
    elif args.kaggle_zip:
        X, y, names, skipped, args.source_sha256 = load_kaggle(
            args.kaggle_zip, args.cache_dir, args.per_class, args.seed, features
        )
    else:
        X, y, names, skipped = load_data(args.data, args.per_class, args.seed)
    run(X, y, names, skipped, args)


if __name__ == "__main__":
    main()
