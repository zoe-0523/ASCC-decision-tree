"""Training-only backend prototype; excluded from formal AHDT runs.

Uses sklearn's own initialization and Lloyd kernels with the same operation
order, five starts, random draws and convergence test. Removes repeated input
validation and reuses the identical pairwise-distance matrix across k values.
Internal API version is pinned. No alternative clustering objective is used.
"""
import numpy as np
import sklearn
from sklearn.cluster._kmeans import _kmeans_plusplus,_kmeans_single_lloyd,_is_same_clustering,_tolerance
from sklearn.metrics.pairwise import pairwise_distances
from sklearn.metrics.cluster._unsupervised import _silhouette_reduce
from sklearn.utils.extmath import row_norms
from threadpoolctl import threadpool_limits


def reference_kmeans(values,k,seed=42,initial=None):
    if sklearn.__version__!='1.8.0':raise RuntimeError('Prototype requires the pinned sklearn 1.8.0 kernels')
    X=np.array(values,dtype=np.float64,order='C',copy=True).reshape(-1,1)
    if not np.isfinite(X).all() or len(X)<k:raise ValueError('Invalid one-dimensional K-means input')
    tol=_tolerance(X,1e-4);mean=X.mean(axis=0);X-=mean
    norms=row_norms(X,squared=True);weights=np.ones(len(X));rng=np.random.RandomState(seed)
    best=None
    # The caller controls BLAS once around the full feature loop.
    single=getattr(_kmeans_single_lloyd,'__wrapped__',_kmeans_single_lloyd)
    for _ in range(5 if initial is None else 1):
        centers=(_kmeans_plusplus(X,k,norms,weights,rng)[0] if initial is None else
                 np.array(initial,dtype=float,order='C',copy=True).reshape(-1,1)-mean)
        labels,inertia,centers,iterations=single(X,weights,centers,max_iter=300,tol=tol,n_threads=1)
        if best is None or (inertia<best[1] and not _is_same_clustering(labels,best[0],k)):
            best=labels,inertia,centers,iterations
    labels,inertia,centers,iterations=best;centers+=mean
    return centers[:,0],labels


def absolute_silhouette(distances,labels):
    _,encoded=np.unique(labels,return_inverse=True);frequency=np.bincount(encoded)
    intra,inter=_silhouette_reduce(distances,start=0,labels=encoded,label_freqs=frequency)
    with np.errstate(divide='ignore',invalid='ignore'):
        intra/=(frequency-1).take(encoded,mode='clip')
        score=(inter-intra)/np.maximum(intra,inter)
    return float(np.abs(np.nan_to_num(score)).mean())


def discretize_for_verification(X,seed=42,k_max=10):
    from ahdt import repair_singletons
    X=np.asarray(X,dtype=float);out=np.zeros(X.shape,dtype=np.int16);centers_all=[]
    with threadpool_limits(limits=1):
        for j in range(X.shape[1]):
            values=X[:,j];unique=np.unique(values)
            if len(unique)<2:centers=np.array([values[0]])
            elif len(values)<3:centers=unique
            else:
                best=-np.inf;centers=None
                distances=pairwise_distances(values[:,None])
                for k in range(2,min(k_max,len(unique),len(values)-1)+1):
                    _,labels=reference_kmeans(values,k,seed)
                    labels,candidate=repair_singletons(values,labels,seed,'sklearn')
                    count=len(np.unique(labels))
                    if count<2 or count>=len(values):continue
                    score=absolute_silhouette(distances,labels)
                    if score>best:best=score;centers=candidate
                if centers is None:centers=np.array([values.mean()])
            out[:,j]=np.argmin(abs(values[:,None]-centers[None,:]),axis=1);centers_all.append(centers)
    return out,centers_all
