"""Image perturbations, archive identity and cross-dataset duplicate checks."""
import hashlib
import re
from collections import defaultdict
from io import BytesIO
from pathlib import PurePosixPath
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps, ImageFilter
from tqdm import tqdm

CORRUPTIONS = ("noise", "blur", "occlusion")
EXTRA = ("noise_low", "noise_high", "blur_low", "blur_high",
         "occlusion_low", "occlusion_high", "mixed", "jpeg")


def archive_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def medium(image, condition):
    # Preserve the earlier image-space definitions exactly.
    if condition == "clean":
        return image
    if condition == "blur":
        return image.filter(ImageFilter.GaussianBlur(max(image.size)*2.0/128))
    a = np.asarray(image)
    if condition == "noise":
        seed = int.from_bytes(hashlib.sha256(a.tobytes()).digest()[:8], "little")
        rng = np.random.default_rng(seed)
        return Image.fromarray(np.clip(a.astype(np.float32)+rng.normal(0,20,a.shape),0,255).astype(np.uint8))
    if condition == "occlusion":
        b=a.copy()
        h,w=b.shape[:2]
        b[5*h//16:11*h//16,5*w//16:11*w//16]=127
        return Image.fromarray(b)
    raise ValueError(condition)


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


def hashes(image):
    im=ImageOps.exif_transpose(image).convert("RGB")
    exact=hashlib.sha256(str(im.size).encode()+im.tobytes()).digest()
    g=np.asarray(im.convert("L").resize((9,8),Image.Resampling.LANCZOS))
    bits=(g[:,1:]>g[:,:-1]).ravel()
    dh=int.from_bytes(np.packbits(bits).tobytes(),"big")
    return exact,dh


def duplicate_index(path):
    exact={}; buckets=defaultdict(list)
    with ZipFile(path) as z:
        for i in tqdm(z.infolist(),desc="Kaggle overlap audit",unit="entry"):
            name=PurePosixPath(i.filename).name
            if not re.fullmatch(r"(cat|dog)\.\d+\.jpg",name,re.I):
                continue
            try:
                with Image.open(BytesIO(z.read(i))) as im:
                    e,h=hashes(im)
            except (OSError,ValueError):
                continue
            exact[e]=name
            for j in range(4):
                buckets[j,(h>>(16*j))&65535].append((h,name))
    return exact,buckets


def match(e,h,index):
    exact,buckets=index
    if e in exact:
        return "exact",exact[e]
    best=(4,"")
    for j in range(4):
        for q,name in buckets.get((j,(h>>(16*j))&65535),()):
            d=(q^h).bit_count()
            if d<best[0]:
                best=d,name
    return ("near",best[1]) if best[0]<=3 else ("","")
