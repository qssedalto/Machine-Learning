"""Classification metrics, paired confidence intervals and output files."""
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score,
    recall_score, f1_score,
)


def sign(scores):
    return np.where(scores >= 0, 1, -1)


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


def accuracy(y, s, threshold=0.):
    return float(balanced_accuracy_score(y, sign(s-threshold)))


def bootstrap_means(delta, y, repeats, seed):
    # Resample images within class, retaining all paired conditions of each image.
    delta = np.asarray(delta)
    rng = np.random.default_rng(seed)
    samples = np.empty(repeats)
    groups = [np.flatnonzero(y == v) for v in (-1,1)]
    for j in range(repeats):
        samples[j] = np.mean([delta[rng.choice(g, len(g), replace=True)].mean() for g in groups])
    return np.quantile(samples, [.025,.975]).tolist()


def save_plot(fig, out, name):
    fig.savefig(out / (name + ".png"), dpi=180)
    fig.savefig(out / (name + ".pdf"))
    plt.close(fig)
