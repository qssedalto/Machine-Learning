"""Deterministic image descriptors and image-space perturbations."""
import hashlib
import numpy as np
from PIL import Image, ImageOps, ImageFilter
from skimage.feature import hog, local_binary_pattern

VERSION = "rgb128-hog16-lbp8-hsv16-v1"
DIMENSION = 1764 + 40 + 48
CORRUPTIONS = ("noise", "blur", "occlusion")


def normalize(v):
    v = np.asarray(v, dtype=np.float32)
    return v / max(float(np.linalg.norm(v)), 1e-12)


def corrupted_image(source, corruption=None):
    with Image.open(source) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        if corruption == "blur":
            im = im.filter(ImageFilter.GaussianBlur(max(im.size) * 2.0 / 128))
        elif corruption == "noise":
            a = np.asarray(im)
            seed = int.from_bytes(hashlib.sha256(a.tobytes()).digest()[:8], "little")
            rng = np.random.default_rng(seed)
            im = Image.fromarray(np.clip(a.astype(np.float32)
                                + rng.normal(0, 20, a.shape), 0, 255).astype(np.uint8))
        elif corruption == "occlusion":
            a = np.asarray(im).copy()
            h, w = a.shape[:2]
            a[5*h//16:11*h//16, 5*w//16:11*w//16] = 127
            im = Image.fromarray(a)
        elif corruption is not None:
            raise ValueError(corruption)
        return im


def fused_features(source, corruption=None):
    return describe_image(corrupted_image(source, corruption))


def describe_image(image):
    im = ImageOps.pad(image, (128, 128), method=Image.Resampling.LANCZOS)
    gray = np.asarray(im.convert("L"))
    shape = hog(gray, orientations=9, pixels_per_cell=(16, 16),
                cells_per_block=(2, 2), block_norm="L2-Hys")
    lbp = local_binary_pattern(gray, 8, 1, method="uniform").astype(np.int32)
    texture = np.concatenate([
        np.bincount(lbp[i:i+64, j:j+64].ravel(), minlength=10)
        for i in (0, 64) for j in (0, 64)
    ])
    hsv = np.asarray(im.convert("HSV"))
    color = np.concatenate([np.histogram(hsv[:, :, i], bins=16, range=(0, 256))[0]
                            for i in range(3)])
    return np.concatenate([normalize(shape), normalize(texture), normalize(color)])
