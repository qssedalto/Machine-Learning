"""Frozen ResNet-18 descriptors, batched inference and reproducible feature caches."""
import hashlib
import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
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
    def __init__(self, device="auto", batch_size=None, workers=None,
                 prefetch_batches=4, zip_in_memory=False):
        available = torch.backends.mps.is_available()
        if device == "auto":
            device = "mps" if available else "cpu"
        if device == "mps" and not available:
            raise RuntimeError("MPS is unavailable; use --device cpu explicitly")
        self.device = torch.device(device)
        cores = os.cpu_count() or 1
        self.batch_size = batch_size if batch_size is not None else (128 if device == "mps" else 32)
        self.workers = workers if workers is not None else min(8 if device == "mps" else 2, cores)
        self.prefetch_batches = prefetch_batches
        self.zip_in_memory = zip_in_memory
        if self.batch_size < 1 or self.workers < 1 or prefetch_batches < 1:
            raise ValueError("batch size, workers and prefetch batches must be positive")
        # Avoid nested CPU thread pools during torchvision preprocessing.
        torch.set_num_threads(1 if device == "mps" else max(1, cores-self.workers))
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
        print(f"Frozen ResNet-18: device={self.device}, batch={self.batch_size}, "
              f"workers={self.workers}, prefetch_batches={self.prefetch_batches}, dim={DIM}", flush=True)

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


def ordered_prefetch(fn, items, workers, limit):
    """Keep a bounded number of outstanding tasks; yield in input order."""
    if workers == 1:
        yield from map(fn, items)
        return
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="cnn-prep") as pool:
        source = iter(items)
        pending = deque()
        for item in source:
            pending.append(pool.submit(fn, item))
            if len(pending) >= limit:
                break
        try:
            while pending:
                result = pending.popleft().result()
                try:
                    pending.append(pool.submit(fn, next(source)))
                except StopIteration:
                    pass
                yield result
        finally:
            for future in pending:
                future.cancel()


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
    workers=getattr(encoder,"workers",1)
    prefetch=getattr(encoder,"prefetch_batches",4)
    # Budget queue by views (each normalized float32 3x224x224 tensor ~0.57 MiB).
    limit=max(workers, (encoder.batch_size*prefetch + len(conditions)-1)//len(conditions))
    started=perf_counter()
    infer_seconds=0.
    wait_seconds=0.
    def prepare(item):
        i,name=item
        # Torch inference mode is thread-local; no grad or graph is needed here.
        with torch.inference_mode():
            image=read(name)
            if any(c in EXTRA for c in conditions):
                extras=dict(variants(image))
            else:
                extras={}
            return i, [(c,encoder.transform(extras[c] if c in EXTRA else medium(image,c)))
                       for c in conditions]
    def flush():
        nonlocal infer_seconds
        if not tensors:
            return
        t=perf_counter()
        z=encoder.embed(tensors)
        infer_seconds+=perf_counter()-t
        for (c,i),v in zip(destinations,z):
            X[c][i]=v
        tensors.clear(); destinations.clear()
    iterator=ordered_prefetch(prepare,enumerate(names),workers,limit)
    with tqdm(total=len(names),desc=f"CNN {tag} ({len(conditions)} views)",unit="image") as bar:
        try:
            while True:
                t=perf_counter()
                try:
                    i,prepared=next(iterator)
                except StopIteration:
                    break
                wait_seconds+=perf_counter()-t
                for c,tensor in prepared:
                    tensors.append(tensor)
                    destinations.append((c,i))
                    if len(tensors)>=encoder.batch_size:
                        flush()
                bar.update(1)
                if (i+1)%200==0:
                    elapsed=max(perf_counter()-started,1e-9)
                    bar.set_postfix(views_s=f"{(i+1)*len(conditions)/elapsed:.1f}",
                                    wait_pct=f"{100*wait_seconds/elapsed:.0f}",refresh=False)
            flush()
        finally:
            iterator.close()
    elapsed=perf_counter()-started
    print(f"CNN {tag}: {len(names)*len(conditions):,} views in {elapsed:.2f}s; "
          f"{len(names)*len(conditions)/max(elapsed,1e-9):.1f} views/s; "
          f"batch inference+transfer={infer_seconds:.2f}s; "
          f"waiting for preprocessing={wait_seconds:.2f}s",flush=True)
    if str(encoder.device)=="mps":
        for label,fn in (("allocated","current_allocated_memory"),("driver","driver_allocated_memory")):
            query=getattr(torch.mps,fn,None)
            if query is not None:
                print(f"MPS {label} memory at extraction end: {query()/2**30:.2f} GiB",flush=True)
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
    source=path
    if getattr(encoder,"zip_in_memory",False):
        print(f"Reading ZIP into RAM: {path.stat().st_size/2**30:.2f} GiB",flush=True)
        source=BytesIO(path.read_bytes())
    with ZipFile(source) as z:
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
