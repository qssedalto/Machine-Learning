"""Evaluate frozen Kaggle models on Oxford-IIIT Pet without refitting."""
import argparse
import hashlib
import json
import re
from collections import defaultdict
from io import BytesIO
from pathlib import Path,PurePosixPath
from zipfile import ZipFile
import numpy as np
from PIL import Image,ImageOps
from sklearn.metrics import roc_auc_score
from tqdm import tqdm
from experiment import metrics,write_csv
from fused_features import fused_features,VERSION,CORRUPTIONS
from severity_data import variants,EXTRA
from fused_features import describe_image
from kaggle_data import archive_hash
from ellipsoid_study import bootstrap_means
from study import sign,save_plot,plt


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


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models",type=Path,required=True)
    p.add_argument("--kaggle-zip",type=Path,required=True)
    p.add_argument("--oxford-root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--bootstrap",type=int,default=2000)
    args=p.parse_args()
    if args.bootstrap<100:
        p.error("bootstrap must be at least 100")
    if args.output.exists() and any(args.output.iterdir()):
        p.error("Output exists")
    with np.load(args.models,allow_pickle=False) as m:
        model={k:m[k] for k in m.files}
    if str(model["feature_version"])!=VERSION or str(model["source_sha256"])!=archive_hash(args.kaggle_zip):
        p.error("Frozen model feature version or Kaggle archive mismatch")
    root=args.oxford_root
    records={}
    for line in (root/"annotations"/"list.txt").read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        name,_,species,_=line.split()
        if species not in ("1","2") or Path(name).name!=name:
            raise ValueError("Invalid Oxford annotation")
        records[name]=-1 if species=="1" else 1
    index=duplicate_index(args.kaggle_zip)
    data=[];labels=[];names=[];audit=[]
    conditions=("clean",*CORRUPTIONS,*EXTRA)
    for name,y in tqdm(sorted(records.items()),desc="Oxford external evaluation",unit="image"):
        path=root/"images"/(name+".jpg")
        try:
            with Image.open(path) as im:
                e,h=hashes(im)
                image=ImageOps.exif_transpose(im).convert("RGB")
            kind,other=match(e,h,index)
            if kind:
                audit.append(dict(image=name,status=kind,kaggle_match=other))
                continue
            views=[fused_features(path,c) for c in (None,*CORRUPTIONS)]
            more=dict(variants(image))
            views.extend(describe_image(more[k]) for k in EXTRA)
        except (OSError,ValueError,Image.DecompressionBombError):
            audit.append(dict(image=name,status="unreadable",kaggle_match=""))
            continue
        X=np.stack(views)
        if not np.isfinite(X).all():
            raise ValueError(f"Nonfinite features: {name}")
        z=((X-model["pca_mean"])@model["components"].T-model["scaler_mean"])/model["scaler_scale"]
        data.append(z@model["weights"].T+model["biases"])
        labels.append(y);names.append(name)
    y=np.asarray(labels);scores=np.asarray(data)
    if set(y)!= {-1,1}:
        raise RuntimeError("Both classes required")
    args.output.mkdir(parents=True,exist_ok=True)
    # Oxford is class-imbalanced: use balanced accuracy for all aggregate comparisons.
    result=[];overall=[];predictions=[];correct={}
    for j,family in enumerate(model["names"].tolist()):
        acc={}
        for k,c in enumerate(conditions):
            s=scores[:,k,j];pred=sign(s)
            m=metrics(y,pred);acc[c]=m["balanced_accuracy"]
            correct[family,c]=pred==y
            result.append(dict(model=family,condition=c,**m,roc_auc=float(roc_auc_score(y,s))))
            predictions.extend(dict(model=family,condition=c,image=n,actual=int(a),prediction=int(b),score=float(v))
                               for n,a,b,v in zip(names,y,pred,s))
        overall.append(dict(model=family,clean=acc["clean"],medium_mean=float(np.mean([acc[k] for k in CORRUPTIONS])),
            extra_mean=float(np.mean([acc[k] for k in EXTRA])),worst_condition=min(acc.values())))
    pairs=[]
    for family,baseline in (("Fixed ellipsoid","Fusion SVM"),("Multi ellipsoid","Fixed ellipsoid"),
                            ("Augmented ellipsoid","Augmented SVM"),("Augmented multi ellipsoid","Augmented ellipsoid")):
        for group,keys in (("clean",("clean",)),("medium",CORRUPTIONS),("extra",EXTRA)):
            delta=np.mean([correct[family,k].astype(float)-correct[baseline,k].astype(float) for k in keys],axis=0)
            lo,hi=bootstrap_means(delta,y,args.bootstrap,42)
            point=np.mean([delta[y==c].mean() for c in (-1,1)])
            pairs.append(dict(model=family,baseline=baseline,group=group,difference=float(point),ci_low=lo,ci_high=hi))
    for n,r in (("overall",overall),("image_robustness",result),("predictions",predictions),("paired_aggregate",pairs)):
        write_csv(args.output/(n+".csv"),r)
    if audit:
        write_csv(args.output/"excluded.csv",audit)
    else:
        (args.output/"excluded.csv").write_text("image,status,kaggle_match\n")
    (args.output/"metadata.json").write_text(json.dumps(dict(dataset="Oxford-IIIT Pet",
        n_annotated=len(records),n_evaluated=len(y),cats=int(np.sum(y==-1)),dogs=int(np.sum(y==1)),
        excluded=len(audit),duplicate_rule="decoded SHA256 or dHash Hamming <=3",
        frozen_model_sha256=archive_hash(args.models),training_source_sha256=str(model["source_sha256"]),
        refitted=False),indent=2))
    fig,ax=plt.subplots(figsize=(10,5),constrained_layout=True)
    for j,k in enumerate(("clean","medium_mean","extra_mean","worst_condition")):
        ax.bar(np.arange(len(overall))+(j-1.5)*.18,[r[k] for r in overall],.18,label=k)
    ax.set(xticks=range(len(overall)),xticklabels=[r["model"] for r in overall],ylabel="Oxford balanced accuracy",ylim=(0,1))
    ax.tick_params(axis="x",labelrotation=20);ax.legend()
    save_plot(fig,args.output,"external_comparison")
    print(json.dumps(overall,indent=2))


if __name__=="__main__":
    main()
