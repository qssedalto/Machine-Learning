"""Fit preprocessing on the training fold and prepare augmented samples."""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from image_data import CORRUPTIONS
from robust_model import uncertainty_shape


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
    order=np.random.default_rng(args.seed).permutation(len(tr))
    aug=np.empty_like(X)
    for j,k in enumerate(CORRUPTIONS):
        ii=order[j::len(CORRUPTIONS)]
        aug[ii]=transform(raw[k][tr[ii]])
    return X,aug,views,pooled,pca,scaler,transform
