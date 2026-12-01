"""Export real held-out cat/dog examples from an existing experiment."""
import argparse
import csv
import shutil
from pathlib import Path, PurePosixPath
from zipfile import ZipFile
from io import BytesIO

import numpy as np
from PIL import Image, ImageOps
from image_data import medium, archive_hash
from evaluation import plt, save_plot


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kaggle-zip", type=Path, required=True)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    with np.load(args.results / "frozen_models.npz", allow_pickle=False) as model:
        if str(model["source_sha256"]) != archive_hash(args.kaggle_zip):
            raise ValueError("Kaggle archive does not match frozen model")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.results / "predictions.csv").open(newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["model"] == "CNN SVM"]
    clean = sorted((r for r in rows if r["condition"] == "clean"),
                   key=lambda r: r["image"])
    lookup = {(r["image"], r["condition"]): r for r in rows}
    if not clean or len({r["image"] for r in clean}) != len(clean):
        raise ValueError("Missing or duplicate clean predictions")
    if len(lookup) != len(rows):
        raise ValueError("Duplicate predictions")
    label = {-1: "Cat", 1: "Dog"}
    conditions = ("clean", "noise", "blur", "occlusion")

    with ZipFile(args.kaggle_zip) as z:
        files = {}
        for item in z.infolist():
            name = PurePosixPath(item.filename).name.lower()
            if name.startswith(("cat.", "dog.")) and name.endswith(".jpg"):
                if name in files:
                    raise ValueError("Duplicate archive image: " + name)
                files[name] = item
        def load(name):
            with Image.open(BytesIO(z.read(files[name.lower()]))) as im:
                return ImageOps.exif_transpose(im).convert("RGB")

        # Fixed alphabetical selection within each true class and outcome.
        fig, axes = plt.subplots(2, 4, figsize=(12, 6),
                                 constrained_layout=True)
        for i, actual in enumerate((-1, 1)):
            for j, correct in enumerate((True, False)):
                pool = [r for r in clean if int(r["actual"]) == actual
                        and (int(r["prediction"]) == actual) == correct]
                for k in range(2):
                    ax = axes[i, 2*j+k]
                    ax.axis("off")
                    if k >= len(pool):
                        ax.set_title("No recorded example")
                        continue
                    r = pool[k]
                    ax.imshow(load(r["image"]))
                    pred = label[int(r["prediction"])]
                    ax.set_title(f'{r["image"]}\nTrue: {label[actual]} / Pred: {pred}',
                                 color="darkgreen" if correct else "darkred",
                                 fontsize=9)
        fig.suptitle("Held-out clean images: actual CNN SVM predictions")
        save_plot(fig, args.output, "16_examples")

        fig, axes = plt.subplots(2, 4, figsize=(12, 6),
                                 constrained_layout=True)
        for i, actual in enumerate((-1, 1)):
            r = next(r for r in clean if int(r["actual"]) == actual)
            im = load(r["image"])
            for j, condition in enumerate(conditions):
                ax = axes[i, j]
                pred = lookup[r["image"], condition]
                ax.imshow(medium(im, condition))
                ax.axis("off")
                ax.set_title(f'{condition}: {r["image"]}\n'
                             f'True: {label[actual]} / Pred: {label[int(pred["prediction"])]}',
                             fontsize=9)
        fig.suptitle("Same held-out images under the actual medium perturbations")
        save_plot(fig, args.output, "16_perturbations")

    # Aggregated metrics contain no original image files.
    shutil.copyfile(args.results / "image_robustness.csv",
                    args.output / "16_conditions.csv")
    print(f"Exported real examples and condition metrics to {args.output}")


if __name__ == "__main__":
    main()
