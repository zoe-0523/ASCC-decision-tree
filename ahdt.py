"""Paper-based AHDT reproduction, with explicit choices for ambiguous details.

Ma et al., Computing 108:175 (2026), equations 1-8, algorithms 1-3.
Unlike the paper-linked binary code, this uses the paper's multiway splits,
30th-percentile DR filter and k=2..10, five K-means starts. The printed
equation (1) uses absolute silhouette values; that literal definition is used
here, whereas the linked code uses the standard signed silhouette mean.
Singleton clusters are merged to their nearest center and Lloyd-refined.
The low-dimensional author experiments are not reproduced by this study.
"""
from __future__ import annotations
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_samples


def dispersion_ratios(X,y):
    X=np.asarray(X);y=np.asarray(y);classes=np.unique(y);n=len(y)
    frequencies=[];sizes=[]
    for c in classes:
        A=X[y==c];sizes.append(len(A))
        frequencies.append([np.unique(A[:,j],return_counts=True)[1].max() for j in range(X.shape[1])])
    frequencies=np.asarray(frequencies,dtype=float);sizes=np.asarray(sizes,dtype=float)
    overall=frequencies.sum(axis=0)/n
    numerator=(sizes[:,None]*(frequencies/sizes[:,None]-overall)**2).sum(axis=0)
    denominator=n*overall*(1-overall)
    return np.sqrt(np.divide(numerator,denominator,out=np.zeros_like(numerator),where=denominator>0))


def relief_weights(X,y,seed=42):
    X=np.asarray(X,dtype=float);y=np.asarray(y);n,p=X.shape
    if n<2:return np.zeros(p)
    ranges=np.ptp(X,axis=0);distances=cdist(X,X,metric='sqeuclidean')
    np.fill_diagonal(distances,np.inf)
    neighbors=np.argsort(distances,axis=1,kind='stable')[:,:min(5,n-1)]
    same=y[neighbors]==y[:,None]
    difference=np.abs(X[neighbors]-X[:,None,:])
    difference=np.divide(difference,ranges[None,None,:],out=np.zeros_like(difference),where=ranges[None,None,:]>0)
    hit=same.sum(axis=1);miss=(~same).sum(axis=1)
    hits=np.divide((difference*same[:,:,None]).sum(axis=1),hit[:,None],out=np.zeros((n,p)),where=hit[:,None]>0)
    misses=np.divide((difference*(~same)[:,:,None]).sum(axis=1),miss[:,None],out=np.zeros((n,p)),where=miss[:,None]>0)
    contrasts=np.maximum(0.,misses-hits)
    if n<=100:return contrasts.mean(axis=0)
    rng=np.random.default_rng(seed);weights=np.zeros(p)
    for j in range(p):
        if ranges[j]>0:weights[j]=contrasts[rng.choice(n,100,replace=False),j].mean()
    return weights


def adaptive_alpha(y,root_retained_features):
    _,counts=np.unique(y,return_counts=True)
    class_factor=min(1.,len(counts)/5)
    feature_factor=.4+.1*min(1.,root_retained_features/20)
    imbalance=.8 if counts.max()/counts.sum()>.7 else .5
    return .3*class_factor+.4*feature_factor+.3*imbalance


def repair_singletons(values,labels,seed,backend='sklearn'):
    """Merge singleton clusters to the nearest nonempty center, then refine."""
    labels=np.asarray(labels).copy()
    for _ in range(11):
        names,counts=np.unique(labels,return_counts=True)
        if len(names)<2:return np.zeros(len(values),dtype=int),np.array([values.mean()])
        centers=np.array([values[labels==c].mean() for c in names])
        singles=names[counts==1]
        if not len(singles):
            remap={int(c):i for i,c in enumerate(names)}
            return np.array([remap[int(c)] for c in labels]),centers
        for singleton in singles:
            present=np.unique(labels)
            if len(present)<2:break
            candidates=present[present!=singleton]
            point=values[labels==singleton]
            if len(point)!=1:continue
            candidate_centers=np.array([values[labels==c].mean() for c in candidates])
            target=candidates[np.argmin(abs(candidate_centers-point[0]))]
            labels[labels==singleton]=target
        present=np.unique(labels)
        if len(present)<2:return np.zeros(len(values),dtype=int),np.array([values.mean()])
        initial=np.array([values[labels==c].mean() for c in present])[:,None]
        if backend=='compiled':
            from kmeans_1d import refine_kmeans_1d
            _,labels=refine_kmeans_1d(values,initial[:,0],seed)
        else:
            model=KMeans(n_clusters=len(present),init=initial,n_init=1,random_state=seed,tol=1e-4,max_iter=300)
            labels=model.fit_predict(values[:,None])
    raise RuntimeError('Singleton merging did not terminate')


class AdaptiveDiscretizer:
    def __init__(self,seed=42,k_max=10,backend='sklearn',checkpoint_path=None,checkpoint_every=256,on_checkpoint=None):
        if backend not in {'compiled','sklearn'}:raise ValueError('Unknown K-means backend')
        if checkpoint_every<1:raise ValueError('Positive preprocessing checkpoint interval required')
        self.seed=seed;self.k_max=k_max;self.backend=backend
        self.checkpoint_path=checkpoint_path;self.checkpoint_every=checkpoint_every;self.on_checkpoint=on_checkpoint

    def fit_transform(self,X):
        X=np.asarray(X,dtype=float)
        if X.ndim!=2 or not len(X) or not X.shape[1] or not np.isfinite(X).all():raise ValueError('Invalid finite training features')
        if self.backend=='compiled':
            from kmeans_1d import discretize_columns
            out,centers,sizes=discretize_columns(X,self.seed,self.k_max)
            self.centers_=[];self.selected_k_=[];self.native_fallback_features_=[]
            for j,count in enumerate(sizes):
                if count<0:
                    fallback=AdaptiveDiscretizer(self.seed,self.k_max,'sklearn')
                    out[:,j]=fallback.fit_transform(X[:,j:j+1])[:,0]
                    c=fallback.centers_[0];self.native_fallback_features_.append(j)
                else:c=centers[j,:count].copy()
                self.centers_.append(c);self.selected_k_.append(len(c))
            return out
        out=np.zeros(X.shape,dtype=np.int16)
        self.centers_=[];self.selected_k_=[]
        checkpoint=None;start_column=0
        if self.checkpoint_path is not None:
            from pathlib import Path
            import hashlib
            from preprocessing_checkpoint import TrainingCheckpoint
            checkpoint=TrainingCheckpoint(self.checkpoint_path,X,self.seed,self.k_max,
                hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
            previous=checkpoint.load()
            if previous is not None:
                bins,self.centers_=previous;start_column=bins.shape[1]
                out[:,:start_column]=bins;self.selected_k_=[len(c) for c in self.centers_]
        self.resumed_columns_=start_column
        for j in range(start_column,X.shape[1]):
            values=X[:,j];unique=np.unique(values)
            if len(unique)<2:
                centers=np.array([values[0]]);labels=np.zeros(len(values),dtype=int)
            elif len(values)<3:
                centers=unique;labels=np.searchsorted(unique,values)
            else:
                best=-np.inf;labels=None;centers=None
                for k in range(2,min(self.k_max,len(unique),len(values)-1)+1):
                    model=KMeans(n_clusters=k,init='k-means++',n_init=5,random_state=self.seed,tol=1e-4,max_iter=300)
                    fitted=model.fit_predict(values[:,None])
                    fitted,candidate_centers=repair_singletons(values,fitted,self.seed,self.backend)
                    count=len(np.unique(fitted))
                    if count<2 or count>=len(values):continue
                    score=float(np.abs(silhouette_samples(values[:,None],fitted)).mean())
                    if score>best:
                        best=score;labels=fitted;centers=candidate_centers
                if labels is None:
                    centers=np.array([values.mean()]);labels=np.zeros(len(values),dtype=int)
            # Use the same nearest-center transform at training and prediction.
            labels=np.argmin(abs(values[:,None]-centers[None,:]),axis=1)
            out[:,j]=labels;self.centers_.append(centers);self.selected_k_.append(len(centers))
            if checkpoint is not None and ((j+1)%self.checkpoint_every==0 or j+1==X.shape[1]):
                checkpoint.save(out,self.centers_)
                if self.on_checkpoint is not None:self.on_checkpoint(j+1,X.shape[1])
        return out

    def transform(self,X):
        X=np.asarray(X,dtype=float)
        if X.ndim!=2 or X.shape[1]!=len(self.centers_) or not np.isfinite(X).all():raise ValueError('Invalid prediction features')
        out=np.zeros(X.shape,dtype=np.int16)
        for j,centers in enumerate(self.centers_):out[:,j]=np.argmin(abs(X[:,j,None]-centers[None,:]),axis=1)
        return out


class AHDT:
    def __init__(self,max_depth=8,min_samples_split=20,seed=42):
        self.max_depth=max_depth;self.min_samples_split=min_samples_split;self.seed=seed

    def fit(self,X,y,discretized=None):
        X=np.asarray(X,dtype=float);y=np.asarray(y)
        if X.ndim!=2 or y.ndim!=1 or len(X)!=len(y) or not len(y) or not np.isfinite(X).all():raise ValueError('Invalid AHDT training data')
        if X.shape[1]<1 or self.max_depth<0 or self.min_samples_split<2:raise ValueError('Invalid AHDT parameters')
        self.classes_,encoded=np.unique(y,return_inverse=True);self.n_features_in_=X.shape[1]
        if discretized is None:
            self.discretizer_=AdaptiveDiscretizer(seed=self.seed)
            Z=self.discretizer_.fit_transform(X)
        else:
            self.discretizer_,Z=discretized
            assert Z.shape==X.shape and np.array_equal(self.discretizer_.transform(X),Z)
        dr=dispersion_ratios(Z,encoded);cut=float(np.quantile(dr,.3))
        self.selected_features_=np.flatnonzero(dr>=cut)
        if not len(self.selected_features_):self.selected_features_=np.array([int(np.argmax(dr))])
        A=Z[:,self.selected_features_];root_dimension=A.shape[1]
        def grow(idx,available,depth):
            labels=encoded[idx];counts=np.bincount(labels,minlength=len(self.classes_))
            node=dict(prob=counts/counts.sum(),depth=depth,n=len(idx),feature=None,children={})
            if depth>=self.max_depth or len(idx)<self.min_samples_split or np.count_nonzero(counts)<=1 or not len(available):return node
            local=A[idx];eligible=[j for j in available if len(np.unique(local[:,j]))>1]
            if not eligible:return node
            alpha=adaptive_alpha(labels,root_dimension)
            scores=alpha*dispersion_ratios(local,labels)+(1-alpha)*relief_weights(local,labels,self.seed)
            maximum=max(scores[j] for j in eligible)
            j=next(j for j in eligible if scores[j]>=maximum-1e-12)
            node.update(feature=int(self.selected_features_[j]),alpha=alpha,wdr=float(scores[j]))
            remaining=[v for v in available if v!=j]
            for category in np.unique(local[:,j]):
                node['children'][int(category)]=grow(idx[local[:,j]==category],remaining,depth+1)
            return node
        self.root_=grow(np.arange(len(y)),list(range(A.shape[1])),0)
        return self

    def predict_proba(self,X):
        Z=self.discretizer_.transform(X);result=[]
        for z in Z:
            node=self.root_
            while node['feature'] is not None:
                child=node['children'].get(int(z[node['feature']]))
                if child is None:break
                node=child
            result.append(node['prob'])
        return np.asarray(result)

    def predict(self,X):return self.classes_[self.predict_proba(X).argmax(1)]

    def structure(self):
        stack=[self.root_];nodes=leaves=depth=0;features=set()
        while stack:
            node=stack.pop();nodes+=1;depth=max(depth,node['depth'])
            if node['feature'] is None:leaves+=1
            else:features.add(node['feature']);stack.extend(node['children'].values())
        return dict(nodes=nodes,leaves=leaves,max_depth=depth,selected_features=sorted(features))
