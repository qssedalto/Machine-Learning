"""Frozen ResNet-18 descriptors, batched inference and reproducible feature caches."""
import hashlib
import json
from io import BytesIO
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile
from zipfile import ZipFile
import re
import numpy as np
import PIL
from PIL import Image, ImageOps, ImageFilter
import torch
import torchvision
from torchvision.models import resnet18, ResNet18_Weights
from tqdm import tqdm
from severity_data import EXTRA, variants
from fused_features import CORRUPTIONS
from kaggle_data import archive_hash

VERSION = "resnet18-imagenet1k-v1-avgpool-512-v1"
DIM = 512
VIEWS = ("clean", *CORRUPTIONS)


class Encoder:
    def __init__(self, device="auto", batch_size=64):
        if batch_size < 1:
            raise ValueError("batch size must be positive")
        available = torch.backends.mps.is_available()
        if device == "auto":
            device = "mps" if available else "cpu"
        if device == "mps" and not available:
            raise RuntimeError("MPS is unavailable; use --device cpu explicitly")
        self.device = torch.device(device)
        self.batch_size = batch_size
        self.weights = ResNet18_Weights.IMAGENET1K_V1
        self.transform = self.weights.transforms()
        self.model = resnet18(weights=self.weights)
        self.model.fc = torch.nn.Identity()
        self.model.eval().requires_grad_(False).to(self.device)
        # Record weight bytes and library versions, not just architecture name.
        h = hashlib.sha256()
        for k, v in self.model.state_dict().items():
            h.update(k.encode())
            h.update(v.detach().cpu().contiguous().numpy().tobytes())
        self.identity = dict(version=VERSION, weights_sha256=h.hexdigest(),
                             torch=str(torch.__version__), torchvision=str(torchvision.__version__),
                             pillow=PIL.__version__)
        print(f"Frozen ResNet-18: device={self.device}, batch={batch_size}, dim={DIM}", flush=True)

    @torch.inference_mode()
    def embed(self, tensors):
        x = torch.stack(tensors).to(self.device)
        z = self.model(x).cpu().numpy().astype(np.float32, copy=False)
        if z.shape != (len(tensors), DIM) or not np.isfinite(z).all():
            raise RuntimeError("Invalid CNN descriptors")
        return z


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


def zip_records(archive):
    result={}
    for i in archive.infolist():
        name=PurePosixPath(i.filename).name.lower()
        m=re.fullmatch(r"(cat|dog)\.\d+\.jpg",name)
        if not m or i.is_dir():
            continue
        if name in result:
            raise ValueError(f"Duplicate image name: {name}")
        result[name]=(i,-1 if m.group(1)=="cat" else 1)
    return result


def build_cache(records, read, digest, conditions, encoder, cache_dir, tag):
    """records are ordered (name, label) pairs; read(name) returns RGB PIL image."""
    names=np.asarray([n for n,_ in records],dtype=str)
    y=np.asarray([v for _,v in records],dtype=np.int8)
    key=hashlib.sha256(json.dumps([tag,digest,names.tolist(),y.tolist(),list(conditions),
        encoder.identity,str(encoder.device),encoder.batch_size],sort_keys=True).encode()).hexdigest()
    cache_dir.mkdir(parents=True,exist_ok=True)
    path=cache_dir/f"cnn-{key}.npz"
    if path.exists():
        print(f"Loading CNN cache: {path.name}",flush=True)
        with np.load(path,allow_pickle=False) as f:
            if not np.array_equal(f["names"],names) or not np.array_equal(f["y"],y):
                raise RuntimeError("CNN cache alignment mismatch")
            return {c:f[c] for c in conditions}
    X={c:np.empty((len(names),DIM),dtype=np.float32) for c in conditions}
    tensors=[]; destinations=[]
    def flush():
        if not tensors:
            return
        z=encoder.embed(tensors)
        for (c,i),v in zip(destinations,z):
            X[c][i]=v
        tensors.clear(); destinations.clear()
    for i,name in enumerate(tqdm(names,desc=f"CNN {tag} ({len(conditions)} views)",unit="image")):
        image=read(name)
        extras=dict(variants(image)) if any(c in EXTRA for c in conditions) else {}
        for c in conditions:
            view=extras[c] if c in EXTRA else medium(image,c)
            tensors.append(encoder.transform(view))
            destinations.append((c,i))
            if len(tensors)>=encoder.batch_size:
                flush()
    flush()
    with NamedTemporaryFile(dir=cache_dir,suffix=".npz",delete=False) as f:
        temp=Path(f.name)
    try:
        np.savez(temp,names=names,y=y,**X)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
    print(f"Saved CNN cache: {path.name}",flush=True)
    return X


def kaggle_views(path,encoder,cache_dir,conditions,selected=None,per_class=0,seed=42):
    digest=archive_hash(path)
    with ZipFile(path) as z:
        lookup=zip_records(z)
        names=np.asarray(sorted(lookup))
        if selected is not None:
            names=np.asarray(selected,dtype=str)
        elif per_class:
            rng=np.random.default_rng(seed)
            names=np.sort(np.concatenate([rng.choice([n for n in names if lookup[n][1]==y],
                               per_class,replace=False) for y in (-1,1)]))
        records=[(n,lookup[n][1]) for n in names]
        def read(name):
            with Image.open(BytesIO(z.read(lookup[name][0]))) as im:
                return ImageOps.exif_transpose(im).convert("RGB")
        # Fail explicitly on corrupt image, rather than silently changing paired samples.
        raw=build_cache(records,read,digest,conditions,encoder,cache_dir,"Kaggle")
    return raw,np.asarray([v for _,v in records]),names,digest
