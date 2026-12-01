"""Apply frozen CNN SVMs to previously observed Oxford images, without refitting."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps
from tqdm import tqdm
from deep_features import Encoder,build_cache,VIEWS,EXTRA
from external_oxford import duplicate_index,hashes,match
from kaggle_data import archive_hash
from experiment import write_csv
from deep_study import evaluate


def main():
    base=Path(__file__).resolve().parent
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models",type=Path,required=True)
    p.add_argument("--kaggle-zip",type=Path,required=True)
    p.add_argument("--oxford-root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--cache-dir",type=Path,default=base/"data"/"feature_cache")
    p.add_argument("--device",choices=["auto","mps","cpu"],default="auto")
    p.add_argument("--batch-size",type=int,default=None,help="MPS default 128; CPU default 32")
    p.add_argument("--workers",type=int,default=None,help="Parallel image preparation workers")
    p.add_argument("--prefetch-batches",type=int,default=4,help="Bounded queue depth in batches")
    args=p.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        p.error("Output exists")
    with np.load(args.models,allow_pickle=False) as f:
        model={k:f[k] for k in f.files}
    if str(model["source_sha256"])!=archive_hash(args.kaggle_zip):
        p.error("Kaggle archive mismatch")
    encoder=Encoder(args.device,args.batch_size,args.workers,args.prefetch_batches)
    if json.loads(str(model["encoder_identity"]))!=encoder.identity:
        p.error("Encoder versions or weights mismatch; reproduce training environment")
    root=args.oxford_root
    text=(root/"annotations"/"list.txt").read_text()
    records={}
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        name,_,species,_=line.split()
        if species not in ("1","2") or Path(name).name!=name:
            raise ValueError("Invalid Oxford annotation")
        records[name]=-1 if species=="1" else 1
    index=duplicate_index(args.kaggle_zip)
    retained=[];audit=[]
    digest=hashlib.sha256(text.encode())
    for name,label in tqdm(sorted(records.items()),desc="Oxford overlap audit",unit="image"):
        path=root/"images"/(name+".jpg")
        try:
            digest.update(path.read_bytes())
            with Image.open(path) as im:
                e,h=hashes(im)
        except (OSError,ValueError,Image.DecompressionBombError):
            audit.append(dict(image=name,status="unreadable",kaggle_match=""))
            continue
        kind,other=match(e,h,index)
        if kind:
            audit.append(dict(image=name,status=kind,kaggle_match=other))
        else:
            retained.append((name,label))
    y=np.asarray([v for _,v in retained])
    names=np.asarray([n for n,_ in retained])
    if set(y)!={-1,1}:
        raise RuntimeError("Both classes required")
    def read(name):
        with Image.open(root/"images"/(name+".jpg")) as im:
            return ImageOps.exif_transpose(im).convert("RGB")
    raw=build_cache(retained,read,digest.hexdigest(),(*VIEWS,*EXTRA),encoder,args.cache_dir,"Oxford")
    scores={}
    for family,w,b in zip(model["names"].tolist(),model["weights"],model["biases"]):
        scores[family]={k:(((v-model["pca_mean"])@model["components"].T-model["scaler_mean"])
                    /model["scaler_scale"])@w+b for k,v in raw.items()}
    args.output.mkdir(parents=True,exist_ok=True)
    if audit:
        write_csv(args.output/"excluded.csv",audit)
    else:
        (args.output/"excluded.csv").write_text("image,status,kaggle_match\n")
    (args.output/"metadata.json").write_text(json.dumps(dict(dataset="Oxford-IIIT Pet",
        n_annotated=len(records),n_evaluated=len(y),cats=int(np.sum(y==-1)),dogs=int(np.sum(y==1)),
        excluded=len(audit),encoder=encoder.identity,device=str(encoder.device),
        batch_size=encoder.batch_size,workers=encoder.workers,prefetch_batches=encoder.prefetch_batches,
        duplicate_rule="decoded SHA256 or dHash Hamming <=3",
        frozen_model_sha256=archive_hash(args.models),refitted=False,
        exploratory=True,previously_observed=True),indent=2))
    evaluate(scores,y,names,args.output)


if __name__=="__main__":
    main()
