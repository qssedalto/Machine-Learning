"""CNN features with linear, ellipsoid and augmentation COPT classifiers."""
import argparse
import json
from pathlib import Path
import cvxpy as cp
import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import roc_auc_score
from tqdm import tqdm
from experiment import metrics, write_csv
from deep_features import Encoder, kaggle_views, VIEWS, EXTRA
from fused_features import CORRUPTIONS
from multi_study import prepare
from robust_model import solve, critical_radius
from ellipsoid_study import accuracy, bootstrap_means
from study import sign, save_plot, plt

FAMILIES=("CNN SVM","CNN ellipsoid","CNN augmented","CNN augmented ellipsoid")
PAIRS=((FAMILIES[1],FAMILIES[0]),(FAMILIES[2],FAMILIES[0]),(FAMILIES[3],FAMILIES[2]))


def configs(args):
    for C in args.C:
        yield FAMILIES[0],C,0.
        yield FAMILIES[2],C,0.
        for a in args.alpha:
            yield FAMILIES[1],C,a
            yield FAMILIES[3],C,a


def fit(cfg,prep,y,solver):
    family,C,alpha=cfg
    X,aug,_,A,*_=prep
    if "augmented" in family:
        X=np.concatenate([X,aug])
        y=np.tile(y,2)
    A=A if alpha else None
    crit=critical_radius(X,y,A)
    w,b,info=solve(X,y,C,alpha*crit,solver,A)
    return w,b,dict(info,critical_radius=crit,rho=alpha*crit)


def evaluate(scores,y,names,out,seed=42,bootstrap=2000):
    result=[];overall=[];predictions=[];correct={}
    for family,views in scores.items():
        acc={}
        for k,s in views.items():
            pred=sign(s)
            m=metrics(y,pred)
            acc[k]=m["balanced_accuracy"]
            correct[family,k]=pred==y
            result.append(dict(model=family,condition=k,**m,roc_auc=float(roc_auc_score(y,s))))
            predictions.extend(dict(model=family,condition=k,image=n,actual=int(a),prediction=int(b),score=float(v))
                for n,a,b,v in zip(names,y,pred,s))
        overall.append(dict(model=family,clean=acc["clean"],
            medium_mean=float(np.mean([acc[k] for k in CORRUPTIONS])),
            extra_mean=float(np.mean([acc[k] for k in EXTRA])),
            worst_condition=min(acc.values())))
    pairs=[]
    for family,baseline in PAIRS:
        for group,keys in (("clean",("clean",)),("medium",CORRUPTIONS),("extra",EXTRA)):
            delta=np.mean([correct[family,k].astype(float)-correct[baseline,k].astype(float) for k in keys],axis=0)
            lo,hi=bootstrap_means(delta,y,bootstrap,seed)
            point=np.mean([delta[y==c].mean() for c in (-1,1)])
            pairs.append(dict(model=family,baseline=baseline,group=group,difference=float(point),ci_low=lo,ci_high=hi))
    for name,rows in (("overall",overall),("image_robustness",result),("predictions",predictions),("paired_aggregate",pairs)):
        write_csv(out/(name+".csv"),rows)
    fig,ax=plt.subplots(figsize=(9,5),constrained_layout=True)
    for j,k in enumerate(("clean","medium_mean","extra_mean","worst_condition")):
        ax.bar(np.arange(len(overall))+(j-1.5)*.18,[r[k] for r in overall],.18,label=k)
    ax.set(xticks=range(len(overall)),xticklabels=[r["model"] for r in overall],ylabel="Balanced accuracy",ylim=(0,1))
    ax.tick_params(axis="x",labelrotation=15);ax.legend()
    save_plot(fig,out,"comparison")
    print(json.dumps(overall,indent=2))


def main():
    base=Path(__file__).resolve().parent
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kaggle-zip",type=Path,required=True)
    p.add_argument("--output",type=Path)
    p.add_argument("--cache-dir",type=Path,default=base/"data"/"feature_cache")
    p.add_argument("--device",choices=["auto","mps","cpu"],default="auto")
    p.add_argument("--batch-size",type=int,default=None,help="MPS default 128; CPU default 32")
    p.add_argument("--workers",type=int,default=None,help="Parallel image preparation workers")
    p.add_argument("--prefetch-batches",type=int,default=4,help="Bounded queue depth in batches")
    p.add_argument("--zip-in-memory",action="store_true",help="Keep compressed Kaggle archive in RAM")
    p.add_argument("--per-class",type=int,default=0)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--folds",type=int,default=5)
    p.add_argument("--components",type=int,default=80)
    p.add_argument("--C",type=float,nargs="+",default=[1,10,100])
    p.add_argument("--alpha",type=float,nargs="+",default=[.025,.1,.25])
    p.add_argument("--clean-tolerance",type=float,default=.02)
    p.add_argument("--solver",choices=["COPT","CLARABEL"],default="COPT")
    args=p.parse_args()
    args.shrinkage=[.1]
    if (args.per_class<0 or args.folds<2 or args.components<1 or args.seed<0 or (args.batch_size is not None and args.batch_size<1)
        or not 0<=args.clean_tolerance<=1 or any(not np.isfinite(c) or c<=0 for c in args.C)
        or any(not 0<a<1 for a in args.alpha)):
        p.error("Invalid parameters")
    if args.solver not in cp.installed_solvers():
        p.error(f"{args.solver} unavailable")
    out=args.output or base/"results"/f"deep_{args.solver.lower()}_{args.per_class or 'all'}_seed{args.seed}"
    if out.exists() and any(out.iterdir()):
        p.error(f"Output exists: {out}; choose --output")
    out.mkdir(parents=True,exist_ok=True)
    encoder=Encoder(args.device,args.batch_size,args.workers,args.prefetch_batches,args.zip_in_memory)
    raw,y,names,digest=kaggle_views(args.kaggle_zip,encoder,args.cache_dir,VIEWS,
                                  per_class=args.per_class,seed=args.seed)
    tr,te=train_test_split(np.arange(len(y)),test_size=.2,stratify=y,random_state=args.seed)
    if min(np.sum(y[tr]==-1),np.sum(y[tr]==1))<args.folds:
        p.error("Too few samples for folds")
    write_csv(out/"split.csv",[dict(image=names[i],label=int(y[i]),split=s)
        for s,ii in (("train",tr),("test",te)) for i in ii])
    jobs=list(dict.fromkeys(configs(args)));rows=[]
    cv=StratifiedKFold(args.folds,shuffle=True,random_state=args.seed)
    for fold,(a,b) in enumerate(cv.split(tr,y[tr]),1):
        prep=prepare(raw,tr[a],tr[b],args)
        for cfg in tqdm(jobs,desc=f"Fold {fold}/{args.folds}",unit="solve"):
            w,bias,info=fit(cfg,prep,y[tr[a]],args.solver)
            scores={k:v@w+bias for k,v in prep[2].items()}
            acc={k:accuracy(y[tr[b]],s) for k,s in scores.items()}
            rows.append(dict(fold=fold,model=cfg[0],C=cfg[1],alpha=cfg[2],**acc,
                degenerate=bool(info["degenerate"] or len(np.unique(sign(scores["clean"])))<2),
                seconds=info["seconds"]))
        write_csv(out/"validation_folds.csv",rows)
    summaries=[]
    for cfg in jobs:
        rr=[r for r in rows if (r["model"],r["C"],r["alpha"])==cfg]
        acc={k:float(np.mean([r[k] for r in rr])) for k in VIEWS}
        summaries.append(dict(model=cfg[0],C=cfg[1],alpha=cfg[2],**acc,
            medium_mean=float(np.mean([acc[k] for k in CORRUPTIONS])),
            worst_medium=min(acc[k] for k in CORRUPTIONS),valid=not any(r["degenerate"] for r in rr)))
    write_csv(out/"validation_summary.csv",summaries)
    chosen={}
    for family in FAMILIES:
        pool=[r for r in summaries if r["model"]==family and r["valid"]]
        if not pool:
            raise RuntimeError(f"No nondegenerate candidate: {family}")
        if family==FAMILIES[0]:
            eligible=pool
            key=lambda r:(r["clean"],r["medium_mean"])
        else:
            eligible=[r for r in pool if r["clean"]>=chosen[FAMILIES[0]]["clean"]-args.clean_tolerance]
            key=lambda r:(r["worst_medium"],r["medium_mean"],r["clean"])
        chosen[family]=dict(max(eligible or pool,key=key),clean_constraint_met=bool(eligible))
    (out/"selected.json").write_text(json.dumps(chosen,indent=2))
    prep=prepare(raw,tr,te,args)
    _,_,views,_,_,pca,scaler,transform=prep
    weights=[];biases=[];infos={}
    for family,r in chosen.items():
        w,b,info=fit((family,r["C"],r["alpha"]),prep,y[tr],args.solver)
        weights.append(w);biases.append(b);infos[family]=info
    np.savez(out/"frozen_models.npz",names=np.asarray(list(chosen)),weights=np.stack(weights),
        biases=np.asarray(biases),pca_mean=pca.mean_,components=pca.components_,
        scaler_mean=scaler.mean_,scaler_scale=scaler.scale_,
        encoder_identity=np.asarray(json.dumps(encoder.identity,sort_keys=True)),
        source_sha256=np.asarray(digest))
    (out/"metadata.json").write_text(json.dumps(dict(source_sha256=digest,seed=args.seed,
        folds=args.folds,solver=args.solver,encoder=encoder.identity,device=str(encoder.device),
        n_train=len(tr),n_test=len(te),exploratory=True,models=infos,
        batch_size=encoder.batch_size,workers=encoder.workers,prefetch_batches=encoder.prefetch_batches),indent=2))
    extra,ey,en,ed=kaggle_views(args.kaggle_zip,encoder,args.cache_dir,EXTRA,selected=names[te])
    if ed!=digest or not np.array_equal(ey,y[te]) or not np.array_equal(en,names[te]):
        raise RuntimeError("Extra feature alignment mismatch")
    views.update({k:transform(v) for k,v in extra.items()})
    scores={family:{k:v@w+b for k,v in views.items()} for family,w,b in zip(chosen,weights,biases)}
    evaluate(scores,y[te],names[te],out,args.seed)
    print(f"Results: {out.resolve()}")


if __name__=="__main__":
    main()
