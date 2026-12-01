"""Compare pooled and corruption-specific ellipsoids; freeze Kaggle models for transfer."""
import argparse
import json
from pathlib import Path
import numpy as np
import cvxpy as cp
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import roc_auc_score
from tqdm import tqdm
from experiment import metrics, write_csv
from kaggle_data import load_kaggle
from fused_features import fused_features, VERSION, DIMENSION, CORRUPTIONS
from robust_model import uncertainty_shape, solve, critical_radius
from multi_model import solve_union
from ellipsoid_study import accuracy, bootstrap_means
from study import sign, save_plot, plt
from severity_data import load_extra, EXTRA

BASE = ("Fusion SVM","Fixed ellipsoid","Augmented SVM","Augmented ellipsoid")
FAMILIES = (*BASE,"Multi ellipsoid","Augmented multi ellipsoid")
VIEWS = ("clean",*CORRUPTIONS)


def prepare(raw,tr,va,args):
    pca=PCA(n_components=min(args.components,len(tr)-1,raw['clean'].shape[1]),
            svd_solver="randomized",random_state=args.seed)
    X=pca.fit_transform(raw["clean"][tr])
    scaler=StandardScaler().fit(X)
    X=scaler.transform(X)
    def transform(z):
        return scaler.transform(pca.transform(z))
    views={k:transform(v[va]) for k,v in raw.items()}
    cal=np.random.default_rng(args.seed).choice(tr,min(1500,len(tr)),replace=False)
    origin=transform(raw["clean"][cal])
    shifts=[transform(raw[k][cal])-origin for k in CORRUPTIONS]
    pooled=uncertainty_shape(shifts,.1)
    shapes={s:[uncertainty_shape([D],s) for D in shifts] for s in args.shrinkage}
    order=np.random.default_rng(args.seed).permutation(len(tr))
    aug=np.empty_like(X)
    for j,k in enumerate(CORRUPTIONS):
        ii=order[j::len(CORRUPTIONS)]
        aug[ii]=transform(raw[k][tr[ii]])
    return X,aug,views,pooled,shapes,pca,scaler,transform


def configs(args):
    yield ("Fusion SVM",10.,0.,.1)
    yield ("Fixed ellipsoid",100.,.25,.1)
    yield ("Augmented SVM",100.,0.,.1)
    yield ("Augmented ellipsoid",100.,.1,.1)
    for family in FAMILIES[4:]:
        for C in args.C:
            for a in args.alpha:
                for s in args.shrinkage:
                    yield family,C,a,s


def fit(cfg,prepared,y,solver):
    family,C,a,s=cfg
    X,aug,_,pooled,shapes,*_=prepared
    if family.startswith("Augmented"):
        X=np.concatenate([X,aug])
        y=np.tile(y,2)
    if "multi" in family.lower():
        return solve_union(X,y,C,a,shapes[s],solver)
    A=pooled if a else None
    return solve(X,y,C,a*critical_radius(X,y,A),solver,A)


def main():
    base=Path(__file__).resolve().parent
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kaggle-zip",type=Path,required=True)
    p.add_argument("--cache-dir",type=Path,default=base/"data"/"feature_cache")
    p.add_argument("--output",type=Path)
    p.add_argument("--per-class",type=int,default=0)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--folds",type=int,default=5)
    p.add_argument("--components",type=int,default=80)
    p.add_argument("--C",type=float,nargs="+",default=[10,100])
    p.add_argument("--alpha",type=float,nargs="+",default=[.025,.05,.1,.25])
    p.add_argument("--shrinkage",type=float,nargs="+",default=[.1,.3])
    p.add_argument("--clean-tolerance",type=float,default=.02)
    p.add_argument("--solver",choices=["COPT","CLARABEL"],default="COPT")
    args=p.parse_args()
    if (args.per_class<0 or args.seed<0 or args.folds<2 or args.components<1
        or not 0<=args.clean_tolerance<=1
        or any(not np.isfinite(c) or c<=0 for c in args.C)
        or any(not 0<a<1 for a in args.alpha)
        or any(not 0<s<=1 for s in args.shrinkage)):
        p.error("Invalid parameters")
    if args.solver not in cp.installed_solvers():
        p.error(f"{args.solver} unavailable")
    out=args.output or base/"results"/f"multi_{args.solver.lower()}_{args.per_class or 'all'}_seed{args.seed}"
    if out.exists() and any(out.iterdir()):
        p.error(f"Output exists: {out}")
    out.mkdir(parents=True,exist_ok=True)
    raw={}; canonical=None
    for k in VIEWS:
        c=None if k=="clean" else k
        X,y,names,_,digest=load_kaggle(args.kaggle_zip,args.cache_dir,args.per_class,args.seed,
            lambda src:fused_features(src,c),feature_version=VERSION+("" if c is None else "-"+c+"-v1"),
            dimension=DIMENSION)
        if canonical is None:
            canonical=(y,names,digest)
        elif not (np.array_equal(y,canonical[0]) and np.array_equal(names,canonical[1]) and digest==canonical[2]):
            raise RuntimeError("Cache sample mismatch")
        raw[k]=X
    y,names,digest=canonical
    tr,te=train_test_split(np.arange(len(y)),test_size=.2,stratify=y,random_state=args.seed)
    if min(np.sum(y[tr]==-1),np.sum(y[tr]==1))<args.folds:
        p.error("Not enough samples for CV")
    write_csv(out/"split.csv",[dict(image=names[i],label=int(y[i]),split=s)
        for s,ii in (("train",tr),("test",te)) for i in ii])
    jobs=list(dict.fromkeys(configs(args)))
    rows=[]
    cv=StratifiedKFold(args.folds,shuffle=True,random_state=args.seed)
    for fold,(a,b) in enumerate(cv.split(tr,y[tr]),1):
        prep=prepare(raw,tr[a],tr[b],args)
        for cfg in tqdm(jobs,desc=f"Fold {fold}/{args.folds}",unit="solve"):
            w,bias,info=fit(cfg,prep,y[tr[a]],args.solver)
            scores={k:v@w+bias for k,v in prep[2].items()}
            acc={k:accuracy(y[tr[b]],s) for k,s in scores.items()}
            rows.append(dict(fold=fold,model=cfg[0],C=cfg[1],alpha=cfg[2],shrinkage=cfg[3],
                **acc,medium_mean=float(np.mean([acc[k] for k in CORRUPTIONS])),
                worst_medium=min(acc[k] for k in CORRUPTIONS),
                degenerate=bool(info["degenerate"] or len(np.unique(sign(scores["clean"])))<2),
                seconds=info["seconds"]))
        write_csv(out/"validation_folds.csv",rows)
    summaries=[]
    for cfg in jobs:
        rr=[r for r in rows if (r["model"],r["C"],r["alpha"],r["shrinkage"])==cfg]
        summaries.append(dict(model=cfg[0],C=cfg[1],alpha=cfg[2],shrinkage=cfg[3],
            clean=float(np.mean([r["clean"] for r in rr])),
            medium_mean=float(np.mean([r["medium_mean"] for r in rr])),
            worst_medium=float(min(np.mean([r[k] for r in rr]) for k in CORRUPTIONS)),
            valid=not any(r["degenerate"] for r in rr)))
    write_csv(out/"validation_summary.csv",summaries)
    cutoff=summaries[0]["clean"]-args.clean_tolerance
    chosen={}
    for family in FAMILIES:
        pool=[r for r in summaries if r["model"]==family and r["valid"]]
        if not pool:
            raise RuntimeError(f"No nondegenerate candidate: {family}")
        eligible=[r for r in pool if r["clean"]>=cutoff]
        # Optimize worst corruption first, then mean; fixed baselines have one candidate.
        chosen[family]=dict(max(eligible or pool,key=lambda r:(r["worst_medium"],r["medium_mean"],r["clean"])),
                            clean_constraint_met=bool(eligible))
    (out/"selected.json").write_text(json.dumps(chosen,indent=2))
    prep=prepare(raw,tr,te,args)
    _,_,views,_,_,pca,scaler,transform=prep
    weights=[]; biases=[]; infos={}
    # Freeze before accessing extra or external test data.
    for family,r in chosen.items():
        w,b,info=fit((family,r["C"],r["alpha"],r["shrinkage"]),prep,y[tr],args.solver)
        weights.append(w);biases.append(b);infos[family]=info
    np.savez(out/"frozen_models.npz",names=np.asarray(list(chosen)),weights=np.stack(weights),
        biases=np.asarray(biases),pca_mean=pca.mean_,components=pca.components_,
        scaler_mean=scaler.mean_,scaler_scale=scaler.scale_,
        feature_version=np.asarray(VERSION),source_sha256=np.asarray(digest))
    (out/"metadata.json").write_text(json.dumps(dict(source_sha256=digest,seed=args.seed,
        components=args.components,folds=args.folds,solver=args.solver,
        n_train=len(tr),n_test=len(te),exploratory=True,models=infos),indent=2))
    extra=load_extra(args.kaggle_zip,names[te],digest,args.cache_dir)
    views.update({k:transform(v) for k,v in extra.items()})
    result=[];overall=[];predictions=[];correct={}
    for family,w,b in zip(chosen,weights,biases):
        acc={}
        for k,v in views.items():
            s=v@w+b; pred=sign(s)
            acc[k]=accuracy(y[te],s)
            correct[family,k]=pred==y[te]
            result.append(dict(model=family,condition=k,**metrics(y[te],pred),
                roc_auc=float(roc_auc_score(y[te],s))))
            predictions.extend(dict(model=family,condition=k,image=names[i],actual=int(y[i]),
                prediction=int(q),score=float(t)) for i,q,t in zip(te,pred,s))
        overall.append(dict(model=family,clean=acc["clean"],medium_mean=float(np.mean([acc[k] for k in CORRUPTIONS])),
            extra_mean=float(np.mean([acc[k] for k in EXTRA])),worst_condition=min(acc.values())))
    pairs=[]
    for family,baseline in (("Multi ellipsoid","Fixed ellipsoid"),("Augmented multi ellipsoid","Augmented ellipsoid")):
        for group,keys in (("clean",("clean",)),("medium",CORRUPTIONS),("extra",EXTRA)):
            delta=np.mean([correct[family,k].astype(float)-correct[baseline,k].astype(float) for k in keys],axis=0)
            lo,hi=bootstrap_means(delta,y[te],2000,args.seed)
            point=np.mean([delta[y[te]==c].mean() for c in (-1,1)])
            pairs.append(dict(model=family,baseline=baseline,group=group,difference=float(point),ci_low=lo,ci_high=hi))
    for name,data in (("overall",overall),("image_robustness",result),("predictions",predictions),("paired_aggregate",pairs)):
        write_csv(out/(name+".csv"),data)
    fig,ax=plt.subplots(figsize=(10,5),constrained_layout=True)
    for i,key in enumerate(("clean","medium_mean","extra_mean","worst_condition")):
        ax.bar(np.arange(len(overall))+(i-1.5)*.18,[r[key] for r in overall],.18,label=key)
    ax.set(xticks=range(len(overall)),xticklabels=[r["model"] for r in overall],ylabel="Balanced accuracy",ylim=(0,1))
    ax.tick_params(axis="x",labelrotation=20);ax.legend()
    save_plot(fig,out,"comparison")
    print(json.dumps(overall,indent=2))
    print(f"Results: {out.resolve()}")


if __name__=="__main__":
    main()
