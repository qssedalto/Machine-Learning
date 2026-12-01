"""Additional held-out image corruptions; decode each image once."""
import hashlib
import json
from io import BytesIO
from pathlib import PurePosixPath
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

import numpy as np
import PIL
import skimage
from PIL import Image, ImageOps, ImageFilter
from tqdm import tqdm
from fused_features import describe_image, DIMENSION

# Fixed before evaluating the held-out images. Medium variants reuse study.py caches.
EXTRA = ("noise_low", "noise_high", "blur_low", "blur_high",
         "occlusion_low", "occlusion_high", "mixed", "jpeg")
VERSION = "heldout-severity-v1"


def variants(image):
    a = np.asarray(image)
    h, w = a.shape[:2]
    seed = int.from_bytes(hashlib.sha256(a.tobytes()).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, 1, a.shape).astype(np.float32)
    def noisy(sigma):
        return Image.fromarray(np.clip(a.astype(np.float32) + sigma * noise, 0, 255).astype(np.uint8))
    def blurred(radius):
        return image.filter(ImageFilter.GaussianBlur(max(h, w) * radius / 128))
    def occluded(fraction):
        b = a.copy()
        # Match old centered mask geometry, with different side lengths.
        lo, hi = (1 - fraction) / 2, (1 + fraction) / 2
        b[int(h*lo):int(h*hi), int(w*lo):int(w*hi)] = 127
        return Image.fromarray(b)
    yield "noise_low", noisy(10)
    yield "noise_high", noisy(40)
    yield "blur_low", blurred(1)
    yield "blur_high", blurred(4)
    yield "occlusion_low", occluded(0.1875)
    yield "occlusion_high", occluded(0.5625)
    yield "mixed", noisy(20).filter(ImageFilter.GaussianBlur(max(h,w)*2/128))
    buf = BytesIO()
    image.save(buf, "JPEG", quality=15)
    buf.seek(0)
    with Image.open(buf) as jpeg:
        yield "jpeg", jpeg.convert("RGB")


def load_extra(zip_path, names, digest, cache_dir):
    names = np.asarray(names, dtype=str)
    key = hashlib.sha256(json.dumps([VERSION, digest, names.tolist(),
                         PIL.__version__, skimage.__version__]).encode()).hexdigest()
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"severity-{key}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            if not np.array_equal(saved["names"], names):
                raise ValueError("Severity cache order mismatch")
            return {k: saved[k] for k in EXTRA}
    X = {k: np.empty((len(names), DIMENSION), dtype=np.float32) for k in EXTRA}
    with ZipFile(zip_path) as archive:
        mapping = {PurePosixPath(i.filename).name.lower(): i for i in archive.infolist()
                   if not i.is_dir()}
        for j, name in enumerate(tqdm(names, desc="Held-out severity variants", unit="image")):
            with Image.open(BytesIO(archive.read(mapping[name]))) as im:
                image = ImageOps.exif_transpose(im).convert("RGB")
            for k, view in variants(image):
                X[k][j] = describe_image(view)
    if not all(np.isfinite(x).all() for x in X.values()):
        raise ValueError("Non-finite severity features")
    with NamedTemporaryFile(dir=cache_dir, suffix=".npz", delete=False) as tmp:
        from pathlib import Path
        temp = Path(tmp.name)
    try:
        np.savez(temp, names=names, **X)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
    return X
