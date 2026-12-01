"""Focused comparison of ellipsoids, augmentation and shared threshold calibration."""
import argparse
import itertools
import json
from pathlib import Path

import cvxpy as cp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from tqdm import tqdm

from experiment import metrics, write_csv
from fused_features import fused_features, VERSION, DIMENSION, CORRUPTIONS
from kaggle_data import load_kaggle
from robust_model import critical_radius, uncertainty_shape, solve
from severity_data import load_extra, EXTRA
from study import representation, save_plot, sign

FAMILIES = ("Fusion SVM", "Fixed ellipsoid", "Tuned ellipsoid",
            "Augmented SVM", "Augmented ellipsoid")
BASELINE = {"Fixed ellipsoid": "Fusion SVM", "Tuned ellipsoid": "Fusion SVM",
            "Augmented SVM": "Fusion SVM", "Augmented ellipsoid": "Augmented SVM"}
VIEWS = ("clean", *CORRUPTIONS)


def configs(args):
    for C in args.C:
        yield ("Fusion SVM", C, 0., 1.)
        yield ("Augmented SVM", C, 0., 1.)
        for a in args.alpha:
            for shrink in args.shrinkage:
                yield ("Tuned ellipsoid", C, a, shrink)
                yield ("Augmented ellipsoid", C, a, shrink)
    # Exact previous ellipsoid configuration, fixed rather than tuned.
    yield ("Fixed ellipsoid", 100., .25, .1)


def prep(raw, tr, va, args):
    X, views, transform = representation(raw, tr, va, args.components, args.seed)
    shifts = []
    cal = np.random.default_rng(args.seed).choice(len(tr), min(1500, len(tr)), replace=False)
    # X is fit_transform output; use transform on original rows for paired differences.
    origin = transform(raw["clean"][tr[cal]])
    for k in CORRUPTIONS:
        shifts.append(transform(raw[k][tr[cal]]) - origin)
    # Exactly one deterministic corruption per training image, balanced across corruption types.
    order = np.random.default_rng(args.seed).permutation(len(tr))
    aug = np.empty_like(X)
    for j, k in enumerate(CORRUPTIONS):
        ii = order[j::len(CORRUPTIONS)]
        aug[ii] = transform(raw[k][tr[ii]])
    shapes = {s: uncertainty_shape(shifts, s) for s in set([.1, *args.shrinkage])}
    return X, aug, views, transform, shapes


def fit(config, prepared, y, solver):
    family, C, alpha, shrink = config
    X, aug, _, _, shapes = prepared
    if family.startswith("Augmented"):
        X = np.concatenate([X, aug])
        y = np.tile(y, 2)
    A = shapes[shrink] if alpha else None
    crit = critical_radius(X, y, A)
    w, b, info = solve(X, y, C, alpha * crit, solver, A)
    return w, b, dict(info, critical_radius=crit, rho=alpha*crit)


def score_views(views, w, b):
    return {k: v @ w + b for k,v in views.items()}


def accuracy(y, s, threshold=0.):
    return float(balanced_accuracy_score(y, sign(s-threshold)))


def summarize(rows, tolerance):
    result = []
    for cfg in dict.fromkeys(r["config"] for r in rows):
        rr = [r for r in rows if r["config"] == cfg]
        family, C, alpha, shrink = cfg
        result.append(dict(family=family, C=C, alpha=alpha, shrinkage=shrink,
                           clean_mean=float(np.mean([r["clean"] for r in rr])),
                           corrupted_mean=float(np.mean([r["corrupted_mean"] for r in rr])),
                           valid=not any(r["degenerate"] for r in rr)))
    chosen = {}
    for family in FAMILIES:
        pool = [r for r in result if r["family"] == family and r["valid"]]
        if not pool:
            raise RuntimeError(f"No nondegenerate candidate for {family}")
        if family == "Fusion SVM":
            eligible = pool
            key = lambda r: (r["clean_mean"], r["corrupted_mean"])
        else:
            # All methods including augmentation must preserve the same clean baseline.
            cutoff = chosen["Fusion SVM"]["clean_mean"] - tolerance
            eligible = [r for r in pool if r["clean_mean"] >= cutoff]
            key = lambda r: (r["corrupted_mean"], r["clean_mean"])
        best = max(eligible or pool, key=key)
        chosen[family] = dict(best, clean_constraint_met=bool(eligible))
    return result, chosen


def choose_threshold(y, oof, tolerance):
    # Single threshold across all conditions, including clean; never use test labels.
    candidates = np.unique(np.r_[0., np.quantile(np.concatenate(list(oof.values())),
                                                np.linspace(.05,.95,181))])
    clean0 = accuracy(y, oof["clean"])
    eligible = []
    for t in candidates:
        clean = accuracy(y, oof["clean"], t)
        if clean >= clean0 - tolerance:
            avg = np.mean([accuracy(y, oof[k], t) for k in CORRUPTIONS])
            eligible.append((float(avg), clean, -abs(float(t)), float(t)))
    return max(eligible)[-1]


def holm(pvalues):
    order = np.argsort(pvalues)
    adjusted = np.empty(len(order))
    prev = 0.
    for j, i in enumerate(order):
        prev = max(prev, min(1., (len(order)-j)*pvalues[i]))
        adjusted[i] = prev
    return adjusted


def bootstrap_means(delta, y, repeats, seed):
    # Resample images within class, retaining all paired conditions of each image.
    delta = np.asarray(delta)
    rng = np.random.default_rng(seed)
    samples = np.empty(repeats)
    groups = [np.flatnonzero(y == v) for v in (-1,1)]
    for j in range(repeats):
        samples[j] = np.mean([delta[rng.choice(g, len(g), replace=True)].mean() for g in groups])
    return np.quantile(samples, [.025,.975]).tolist()


def compare(correct, y, repeats, seed):
    rows = []
    for mode in ("raw", "calibrated"):
        for family, baseline in BASELINE.items():
            a, b = correct[mode, family], correct[mode, baseline]
            for k in a:
                wins = int(np.sum(a[k] & ~b[k]))
                losses = int(np.sum(~a[k] & b[k]))
                delta = a[k].astype(float) - b[k].astype(float)
                lo, hi = bootstrap_means(delta,y,repeats,seed)
                rows.append(dict(mode=mode,model=family,baseline=baseline,condition=k,
                    wins=wins,losses=losses,difference=float(delta.mean()),ci_low=lo,ci_high=hi,
                    p=float(binomtest(wins,wins+losses,.5).pvalue) if wins+losses else 1.))
    for r, p in zip(rows, holm([r["p"] for r in rows])):
        r["holm_p"] = float(p)
    aggregates = []
    for mode in ("raw","calibrated"):
        for family, baseline in BASELINE.items():
            a,b = correct[mode,family],correct[mode,baseline]
            for name, keys in (("seen_medium",CORRUPTIONS),("unseen_variants",EXTRA)):
                delta = np.mean([a[k].astype(float)-b[k].astype(float) for k in keys],axis=0)
                lo,hi=bootstrap_means(delta,y,repeats,seed)
                aggregates.append(dict(mode=mode,model=family,baseline=baseline,group=name,
                    difference=float(delta.mean()),ci_low=lo,ci_high=hi))
    return rows, aggregates


def main():
    base = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kaggle-zip",type=Path,required=True)
    p.add_argument("--cache-dir",type=Path,default=base/"data"/"feature_cache")
    p.add_argument("--output",type=Path)
    p.add_argument("--per-class",type=int,default=0)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--folds",type=int,default=5)
    p.add_argument("--components",type=int,default=80)
    p.add_argument("--C",type=float,nargs="+",default=[10,100])
    p.add_argument("--alpha",type=float,nargs="+",default=[.1,.25,.5])
    p.add_argument("--shrinkage",type=float,nargs="+",default=[.025,.1,.3])
    p.add_argument("--clean-tolerance",type=float,default=.02)
    p.add_argument("--bootstrap",type=int,default=2000)
    p.add_argument("--solver",choices=["COPT","CLARABEL"],default="COPT")
    args=p.parse_args()
    if (args.folds<2 or args.components<1 or args.per_class<0 or args.seed<0
        or args.bootstrap<100 or not 0<=args.clean_tolerance<=1
        or any(not np.isfinite(c) or c<=0 for c in args.C)
        or any(not 0<a<1 for a in args.alpha) or any(not 0<s<=1 for s in args.shrinkage)):
        p.error("Invalid parameters")
    if args.solver not in cp.installed_solvers():
        p.error(f"{args.solver} is not installed")
    out=args.output or base/"results"/f"ellipsoid_{args.solver.lower()}_{args.per_class or 'all'}_seed{args.seed}"
    if out.exists() and any(out.iterdir()):
        p.error(f"Output exists: {out}; choose --output")
    out.mkdir(parents=True,exist_ok=True)
    raw={}
    canonical=None
    for k in VIEWS:
        c=None if k=="clean" else k
        X,y,names,_,digest=load_kaggle(args.kaggle_zip,args.cache_dir,args.per_class,args.seed,
            lambda src:fused_features(src,c),feature_version=VERSION+("" if c is None else "-"+c+"-v1"),
            dimension=DIMENSION)
        if canonical is None:
            canonical=(y,names,digest)
        elif not (np.array_equal(y,canonical[0]) and np.array_equal(names,canonical[1]) and digest==canonical[2]):
            raise ValueError("Feature caches disagree")
        raw[k]=X
    y,names,digest=canonical
    tr,te=train_test_split(np.arange(len(y)),test_size=.2,stratify=y,random_state=args.seed)
    if min(np.sum(y[tr]==-1),np.sum(y[tr]==1))<args.folds:
        p.error("Not enough samples for folds")
    write_csv(out/"split.csv",[dict(image=names[i],label=int(y[i]),split=s)
            for s,ii in (("train",tr),("test",te)) for i in ii])
    jobs=list(dict.fromkeys(configs(args)))
    folds=list(StratifiedKFold(args.folds,shuffle=True,random_state=args.seed).split(tr,y[tr]))
    # OOF predictions stored in compact arrays so no extra fitting is needed for calibration.
    oof={cfg:{k:np.empty(len(tr),dtype=np.float32) for k in VIEWS} for cfg in jobs}
    rows=[]
    for fold,(a,b) in enumerate(folds,1):
        prepared=prep(raw,tr[a],tr[b],args)
        for cfg in tqdm(jobs,desc=f"Fold {fold}/{args.folds}",unit="solve"):
            w,bias,info=fit(cfg,prepared,y[tr[a]],args.solver)
            scores=score_views(prepared[2],w,bias)
            acc={k:accuracy(y[tr[b]],s) for k,s in scores.items()}
            for k,s in scores.items():
                oof[cfg][k][b]=s
            rows.append(dict(config=cfg,fold=fold,**acc,**info,
                corrupted_mean=float(np.mean([acc[k] for k in CORRUPTIONS]))))
            rows[-1]["degenerate"] |= len(np.unique(sign(scores["clean"])))<2
        write_csv(out/"validation_folds.csv",[dict(r,config=str(r["config"])) for r in rows])
    summary,chosen=summarize(rows,args.clean_tolerance)
    write_csv(out/"validation_summary.csv",summary)
    for family,r in chosen.items():
        cfg=(family,r["C"],r["alpha"],r["shrinkage"])
        r["threshold"]=choose_threshold(y[tr],oof[cfg],args.clean_tolerance)
    (out/"selected.json").write_text(json.dumps(chosen,indent=2))
    del oof
    # Only after selection: prepare unseen severities on test images.
    prepared=prep(raw,tr,te,args)
    extra=load_extra(args.kaggle_zip,names[te],digest,args.cache_dir)
    views=dict(prepared[2],**{k:prepared[3](v) for k,v in extra.items()})
    del extra
    result=[]; predictions=[]; correct={}; model_info={}
    for family,r in chosen.items():
        cfg=(family,r["C"],r["alpha"],r["shrinkage"])
        w,bias,info=fit(cfg,prepared,y[tr],args.solver)
        model_info[family]=info
        scores=score_views(views,w,bias)
        for mode,t in (("raw",0.),("calibrated",r["threshold"])):
            correct[mode,family]={}
            for k,s in scores.items():
                pred=sign(s-t)
                correct[mode,family][k]=pred==y[te]
                result.append(dict(model=family,mode=mode,condition=k,threshold=t,
                    **metrics(y[te],pred),roc_auc=float(roc_auc_score(y[te],s)),
                    constant_prediction=bool(len(np.unique(pred))<2)))
                predictions.extend(dict(model=family,mode=mode,condition=k,image=names[i],
                    actual=int(y[i]),prediction=int(v),decision_score=float(q))
                    for i,v,q in zip(te,pred,s))
    write_csv(out/"image_robustness.csv",result)
    write_csv(out/"predictions.csv",predictions)
    paired,aggregate=compare(correct,y[te],args.bootstrap,args.seed)
    write_csv(out/"paired_comparison.csv",paired)
    write_csv(out/"paired_aggregate.csv",aggregate)
    overall=[]
    for family in FAMILIES:
        for mode in ("raw","calibrated"):
            rr={r["condition"]:r["balanced_accuracy"] for r in result if r["model"]==family and r["mode"]==mode}
            overall.append(dict(model=family,mode=mode,clean=rr["clean"],
                medium_mean=float(np.mean([rr[k] for k in CORRUPTIONS])),
                extra_mean=float(np.mean([rr[k] for k in EXTRA])),
                worst_condition=min(rr.values())))
    write_csv(out/"overall.csv",overall)
    fig,axes=plt.subplots(1,3,figsize=(13,4),constrained_layout=True,sharey=True)
    for ax,k in zip(axes,CORRUPTIONS):
        for family in FAMILIES:
            rr={r["condition"]:r["balanced_accuracy"] for r in result if r["model"]==family and r["mode"]=="raw"}
            ax.plot([0,1,2,3],[rr["clean"],rr[k+"_low"],rr[k],rr[k+"_high"]],"o-",label=family)
        ax.set(title=k,xticks=[0,1,2,3],xticklabels=["Clean","Low","Medium","High"],ylim=(.4,1))
    axes[0].set_ylabel("Balanced accuracy")
    axes[-1].legend(fontsize=7)
    save_plot(fig,out,"severity_curves")
    fig,ax=plt.subplots(figsize=(10,5),constrained_layout=True)
    for i,family in enumerate(FAMILIES):
        rr=[r for r in overall if r["model"]==family]
        ax.bar(i-.18,rr[0]["extra_mean"],.36,color="C0",label="Raw" if i==0 else None)
        ax.bar(i+.18,rr[1]["extra_mean"],.36,color="C1",label="Calibrated" if i==0 else None)
    ax.set(xticks=range(len(FAMILIES)),xticklabels=FAMILIES,ylabel="Mean unseen-variant balanced accuracy",ylim=(0,1))
    ax.tick_params(axis="x",labelrotation=15); ax.legend()
    save_plot(fig,out,"threshold_comparison")
    (out/"metadata.json").write_text(json.dumps(dict(source_sha256=digest,seed=args.seed,folds=args.folds,
        n_train=len(tr),n_test=len(te),components=args.components,solver=args.solver,
        bootstrap=args.bootstrap,exploratory=True,models=model_info),indent=2))
    print(json.dumps(overall,indent=2))
    print(f"Results: {out.resolve()}")


if __name__=="__main__":
    main()
