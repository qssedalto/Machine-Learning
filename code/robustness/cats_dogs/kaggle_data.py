"""Read labeled Kaggle ZIP archives and cache deterministic HOG features."""
import hashlib
from io import BytesIO
from pathlib import Path, PurePosixPath
import re
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

import numpy as np
import PIL
import skimage
from tqdm import tqdm

# Bump this identifier whenever the HOG or resize procedure changes.
FEATURE_VERSION = "gray64-hog9-cell8-block2-v1"


def archive_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_kaggle(path, cache_dir, per_class, seed, features, *,
                feature_version=FEATURE_VERSION, dimension=1764):
    print(f"Checking archive: {path.name}", flush=True)
    digest = archive_hash(path)
    key = hashlib.sha256(
        f"{digest}:{feature_version}:{PIL.__version__}:{skimage.__version__}".encode()
    ).hexdigest()
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_dir / f"kaggle-{key}.npz"
    if cache.exists():
        print(f"Loading cached features: {cache.name}", flush=True)
        with np.load(cache, allow_pickle=False) as saved:
            X, y, names, skipped = (saved[k] for k in ("X", "y", "names", "skipped"))
    else:
        with ZipFile(path) as archive:
            members = {}
            for info in archive.infolist():
                if info.is_dir():
                    continue
                name = PurePosixPath(info.filename).name
                match = re.fullmatch(r"(cat|dog)\.(\d+)\.jpg", name, re.IGNORECASE)
                if not match:
                    continue
                label = -1 if match.group(1).lower() == "cat" else 1
                normalized = name.lower()
                if normalized in members:
                    raise ValueError(f"Duplicate labeled image: {name}")
                members[normalized] = (info, label)
            if not members:
                raise ValueError("No labeled cat.N.jpg or dog.N.jpg files; use train.zip, not test1.zip")
            X = np.empty((len(members), dimension), dtype=np.float32)
            y = np.empty(len(members), dtype=np.int8)
            names, skipped = [], []
            for name, (info, label) in tqdm(sorted(members.items()),
                                           desc=f"Extracting {feature_version}", unit="image"):
                # Archive I/O and CRC failures are not silently ignored.
                raw = archive.read(info)
                try:
                    vector = features(BytesIO(raw))
                except (OSError, ValueError, PIL.Image.DecompressionBombError):
                    skipped.append(name)
                    continue
                if vector.shape != (dimension,) or not np.isfinite(vector).all():
                    raise ValueError(f"Unexpected HOG vector for {name}")
                i = len(names)
                X[i], y[i] = vector, label
                names.append(name)
            X, y = X[:len(names)], y[:len(names)]
        names, skipped = np.asarray(names, dtype=str), np.asarray(skipped, dtype=str)
        if min(np.sum(y == -1), np.sum(y == 1)) < 5:
            raise ValueError("At least five readable images per class are required")
        with NamedTemporaryFile(dir=cache_dir, suffix=".npz", delete=False) as tmp:
            temp = Path(tmp.name)
        try:
            np.savez(temp, X=X, y=y, names=names, skipped=skipped)
            temp.replace(cache)
        finally:
            temp.unlink(missing_ok=True)
        print(f"Saved feature cache: {cache.name}", flush=True)

    if per_class:
        rng = np.random.default_rng(seed)
        indices = []
        for label in (-1, 1):
            candidates = np.flatnonzero(y == label)
            if len(candidates) < per_class:
                raise ValueError(f"Only {len(candidates)} readable images for label {label}")
            indices.extend(rng.choice(candidates, size=per_class, replace=False))
        indices = np.sort(indices)
        X, y, names = X[indices], y[indices], names[indices]
    print(f"Selected {len(y):,} images: cats={np.sum(y == -1):,}, "
          f"dogs={np.sum(y == 1):,}; unreadable in archive={len(skipped):,}", flush=True)
    return X, y, names, skipped.tolist(), digest
