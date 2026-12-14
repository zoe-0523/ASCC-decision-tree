"""High-dimensional EWDT reproduction with an explicit spectral convention.

Deng et al., Big Data Research 40 (2025) 100530, eqs. (1)-(2), algorithms 1-2.
The paper assigns SVD component importance to attributes without uniquely
specifying the correspondence, especially when p > n. This reproduction
maps component singular values back through squared right-singular loadings:
    w_j = sum_r sigma_r * V[r,j]**2 / sum_r sigma_r.
This preserves all original attributes and is covariant to column permutation.
It is an explicitly documented high-dimensional implementation convention,
not a claim of equivalence to unavailable author code. Continuous features
use training-only three-quantile bins, as in the nominal ID3 adapter. Node
splits maximize w_j * information_gain / split_information; used attributes
are removed on each path. No ensemble estimator is used.
"""
import hashlib
import numpy as np


def spectral_attribute_weights(X):
    X=np.asarray(X,dtype=float)
    if X.ndim!=2 or not len(X) or X.shape[1]<1 or not np.isfinite(X).all():
        raise ValueError('Finite, nonempty training attributes required')
    A=X-X.mean(axis=0)
    _,singular,loadings=np.linalg.svd(A,full_matrices=False)
    total=singular.sum()
    if total<=0:return np.zeros(X.shape[1])
    weights=np.einsum('r,rj,rj->j',singular,loadings,loadings)/total
    weights=np.maximum(weights,0.)
    weights[np.ptp(X,axis=0)==0]=0.
    weights/=weights.sum()
    return weights


def weighted_gain_ratios(Z,y,n_classes,weights):
    Z=np.asarray(Z);y=np.asarray(y,dtype=int);weights=np.asarray(weights,dtype=float)
    n,p=Z.shape
    codes=Z*n_classes+y[:,None]+np.arange(p,dtype=np.int64)*(3*n_classes)
    counts=np.bincount(codes.ravel(),minlength=p*3*n_classes).reshape(p,3,n_classes)
    support=counts.sum(axis=2)
    logs=np.zeros_like(counts,dtype=float)
    np.log2(np.divide(counts,support[:,:,None],out=np.ones_like(counts,dtype=float),where=counts>0),out=logs,where=counts>0)
    conditional=-(counts*logs).sum(axis=(1,2))/n
    parent=np.bincount(y,minlength=n_classes)/n
    entropy=-np.sum(parent[parent>0]*np.log2(parent[parent>0]))
    proportions=support/n
    split_logs=np.zeros_like(proportions)
    np.log2(proportions,out=split_logs,where=proportions>0)
    split_information=-(proportions*split_logs).sum(axis=1)
    gains=np.maximum(entropy-conditional,0.)
    scores=np.divide(weights*gains,split_information,out=np.zeros(p),where=split_information>0)
    return scores,support


class EWDT:
    def __init__(self,max_depth=3,min_samples_leaf=1):
        self.max_depth=max_depth;self.min_samples_leaf=min_samples_leaf

    def fit(self,X,y,cache=None):
        X=np.asarray(X,dtype=float);y=np.asarray(y)
        if X.ndim!=2 or y.ndim!=1 or len(X)!=len(y) or not len(y) or X.shape[1]<1 or not np.isfinite(X).all():
            raise ValueError('Invalid EWDT training data')
        if not isinstance(self.max_depth,int) or self.max_depth<0 or not isinstance(self.min_samples_leaf,int) or self.min_samples_leaf<1:
            raise ValueError('Invalid EWDT tree limits')
        self.classes_,encoded=np.unique(y,return_inverse=True);self.n_features_in_=X.shape[1]
        self.edges_=np.quantile(X,[1/3,2/3],axis=0,method='linear')
        Z=self.discretize(X);k=len(self.classes_)
        training_key=hashlib.sha256(np.ascontiguousarray(X).tobytes()+np.ascontiguousarray(encoded).tobytes()+str(X.shape).encode()).hexdigest()
        if cache is None:cache={}
        if cache.get('training_key')!=training_key:cache.clear();cache.update(training_key=training_key,nodes={})
        def grow(idx,available,depth):
            labels=encoded[idx];counts=np.bincount(labels,minlength=k)
            node=dict(prob=counts/counts.sum(),depth=depth,n=len(idx),feature=None,children={})
            if depth>=self.max_depth or np.count_nonzero(counts)<=1 or not len(available):return node
            key=idx.tobytes(),available.tobytes()
            if key in cache['nodes']:scores,support=cache['nodes'][key]
            else:
                weights=spectral_attribute_weights(X[np.ix_(idx,available)])
                scores,support=weighted_gain_ratios(Z[np.ix_(idx,available)],labels,k,weights)
                cache['nodes'][key]=(scores,support)
            eligible=((support>0).sum(axis=1)>=2)&np.all((support==0)|(support>=self.min_samples_leaf),axis=1)
            if not eligible.any():return node
            position=int(np.argmax(np.where(eligible,scores,-np.inf)));j=int(available[position])
            node.update(feature=j,weighted_gain_ratio=float(scores[position]))
            remaining=available[available!=j]
            for category in np.unique(Z[idx,j]):
                child=idx[Z[idx,j]==category]
                node['children'][int(category)]=grow(child,remaining,depth+1)
            return node
        self.root_=grow(np.arange(len(y)),np.arange(X.shape[1]),0)
        return self

    def discretize(self,X):
        return (X>self.edges_[0]).astype(np.int8)+(X>self.edges_[1]).astype(np.int8)

    def predict_proba(self,X):
        X=np.asarray(X,dtype=float)
        if X.ndim!=2 or X.shape[1]!=self.n_features_in_ or not np.isfinite(X).all():raise ValueError('Invalid EWDT prediction features')
        Z=self.discretize(X);result=[]
        for z in Z:
            node=self.root_
            while node['feature'] is not None:
                child=node['children'].get(int(z[node['feature']]))
                if child is None:break
                node=child
            result.append(node['prob'])
        return np.asarray(result)

    def predict(self,X):return self.classes_[self.predict_proba(X).argmax(axis=1)]

    def structure(self):
        stack=[self.root_];nodes=leaves=depth=0;features=set()
        while stack:
            node=stack.pop();nodes+=1;depth=max(depth,node['depth'])
            if node['feature'] is None:leaves+=1
            else:features.add(node['feature']);stack.extend(node['children'].values())
        return dict(nodes=nodes,leaves=leaves,max_depth=depth,selected_features=sorted(features))
