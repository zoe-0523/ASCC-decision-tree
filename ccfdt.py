"""CCFDT paper reproduction: fixed root kNN graph, retained-edge conflict gain.

Wang et al., ESWA 334 (2027) 134413, equations (1)-(10), algorithm 1.
Gaussian bandwidth is the median positive root-kNN distance, estimated on
training data only; the article says automatically estimated but does not
specify this estimator. Leaf empirical probabilities support the requested
classification metrics; majority-class decisions follow the paper.
"""
from __future__ import annotations
import hashlib
import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import expit


def conflict_terms(support,competition,tau):
    total=support+competition
    contrast=np.divide(competition-support,total,out=np.zeros_like(total,dtype=float),where=total>0)
    return expit(contrast/tau)


def conflict(graph,y,indices,tau=.5):
    indices=np.asarray(indices,dtype=int)
    if not len(indices):raise ValueError('A node must contain samples')
    matrix=graph[np.ix_(indices,indices)]
    same=y[indices,None]==y[None,indices]
    support=(matrix*same).sum(axis=1)
    competition=(matrix*~same).sum(axis=1)
    return float(conflict_terms(support,competition,tau).mean())


def slow_split_scores(X,y,graph,min_samples_leaf=1,tau=.5):
    """Independent literal oracle used for small-data verification only."""
    parent=conflict(graph,y,np.arange(len(y)),tau)
    result=[]
    for j in range(X.shape[1]):
        values=np.unique(X[:,j])
        for a,b in zip(values[:-1],values[1:]):
            threshold=a/2+b/2
            left=np.flatnonzero(X[:,j]<=threshold);right=np.flatnonzero(X[:,j]>threshold)
            if min(len(left),len(right))<min_samples_leaf:continue
            gain=parent-(len(left)*conflict(graph,y,left,tau)+len(right)*conflict(graph,y,right,tau))/len(y)
            result.append((j,float(threshold),float(gain)))
    return result


def best_split(X,y,graph,available_indices,min_samples_leaf,tau,chunk_size=32,all_scores=None,cache_answers=None):
    """Evaluate every distinct adjacent threshold, with equivalent batch algebra."""
    idx=np.asarray(available_indices,dtype=int);n=len(idx)
    if n<2*min_samples_leaf:return None
    values=X[idx];labels=y[idx];matrix=graph[np.ix_(idx,idx)]
    same=labels[:,None]==labels[None,:]
    support_matrix=matrix*same;competition_matrix=matrix*~same
    support=support_matrix.sum(axis=1);competition=competition_matrix.sum(axis=1)
    parent=float(conflict_terms(support,competition,tau).mean())
    rows=np.arange(n)[:,None];cuts=np.arange(1,n)[None,:]
    membership=rows<cuts
    requested=sorted({min_samples_leaf,1,2}) if cache_answers is not None else [min_samples_leaf]
    answers={leaf:None for leaf in requested};currents={leaf:-np.inf for leaf in requested}
    for start in range(0,X.shape[1],chunk_size):
        stop=min(start+chunk_size,X.shape[1])
        order=np.argsort(values[:,start:stop],axis=0,kind='stable').T
        ordered=np.take_along_axis(values[:,start:stop].T,order,axis=1)
        P=support_matrix[order[:,:,None],order[:,None,:]]
        Q=competition_matrix[order[:,:,None],order[:,None,:]]
        lp=np.cumsum(P,axis=2)[:,:,:-1];lq=np.cumsum(Q,axis=2)[:,:,:-1]
        # Reverse cumulative sums preserve exact zero for no retained edges;
        # total-minus-prefix can leave tiny positive roundoff evidence.
        rp=np.cumsum(P[:,:,::-1],axis=2)[:,:,::-1][:,:,1:]
        rq=np.cumsum(Q[:,:,::-1],axis=2)[:,:,::-1][:,:,1:]
        left=conflict_terms(lp,lq,tau);right=conflict_terms(rp,rq,tau)
        gains=parent-np.where(membership[None,:,:],left,right).sum(axis=1)/n
        distinct=ordered[:,:-1]<ordered[:,1:]
        for leaf in requested:
            size_ok=(np.arange(1,n)>=leaf)&(np.arange(n-1,0,-1)>=leaf)
            eligible=distinct&size_ok[None,:]
            eligible_gains=np.where(eligible,gains,-np.inf)
            if all_scores is not None and leaf==min_samples_leaf:
                for feature,cut in np.argwhere(eligible):
                    all_scores.append((start+int(feature),float(ordered[feature,cut]/2+ordered[feature,cut+1]/2),float(gains[feature,cut])))
            flat=int(np.argmax(eligible_gains));feature,cut=np.unravel_index(flat,gains.shape)
            gain=float(eligible_gains[feature,cut])
            # Fixed first-feature/first-threshold tie rule within numerical tolerance.
            if gain>currents[leaf]+1e-12:
                close=np.argwhere(eligible & (gains>=gain-1e-12))
                feature,cut=map(int,close[0]);currents[leaf]=float(gains[feature,cut]);j=start+feature
                answers[leaf]=(j,float(ordered[feature,cut]/2+ordered[feature,cut+1]/2),currents[leaf])
    if cache_answers is not None:cache_answers.update(answers)
    return answers[min_samples_leaf]


class CCFDT:
    def __init__(self,max_depth=3,min_samples_leaf=1,n_neighbors=32,tau=.5,gamma=None):
        self.max_depth=max_depth;self.min_samples_leaf=min_samples_leaf
        self.n_neighbors=n_neighbors;self.tau=tau;self.gamma=gamma

    def fit(self,X,y,cache=None):
        X=np.asarray(X,dtype=float);y=np.asarray(y)
        if X.ndim!=2 or y.ndim!=1 or len(X)!=len(y) or not len(y) or not np.isfinite(X).all():
            raise ValueError('Finite numeric features and nonempty matching labels required')
        if self.tau<=0 or self.n_neighbors<1 or self.min_samples_leaf<1 or self.max_depth<0:
            raise ValueError('Invalid CCFDT parameters')
        self.classes_,encoded=np.unique(y,return_inverse=True)
        self.n_features_in_=X.shape[1]
        fingerprint=hashlib.sha256(np.ascontiguousarray(X).tobytes()+np.ascontiguousarray(encoded).tobytes()+repr((X.shape,self.n_neighbors,self.tau,self.gamma)).encode()).hexdigest()
        if cache is not None and cache.get('fingerprint')==fingerprint:
            graph=cache['graph'];neighbors=cache['neighbors'];self.gamma_=cache['gamma']
        else:
            distances=cdist(X,X,metric='sqeuclidean');np.fill_diagonal(distances,np.inf)
            neighbors=np.argsort(distances,axis=1,kind='stable')[:,:min(self.n_neighbors,len(y)-1)]
            selected=np.take_along_axis(distances,neighbors,axis=1)
            positive=selected[np.isfinite(selected)&(selected>0)]
            self.gamma_=float(self.gamma) if self.gamma is not None else (float(np.sqrt(np.median(positive))) if len(positive) else 1.)
            if not np.isfinite(self.gamma_) or self.gamma_<=0:raise ValueError('Positive finite Gaussian bandwidth required')
            graph=np.zeros((len(y),len(y)),dtype=float)
            graph[np.arange(len(y))[:,None],neighbors]=np.exp(-selected/(2*self.gamma_**2))
            if cache is not None:
                cache.clear();cache.update(fingerprint=fingerprint,graph=graph,neighbors=neighbors,gamma=self.gamma_,splits={})
        self.root_graph_=graph;self.root_neighbors_=neighbors
        self.feature_importances_=np.zeros(X.shape[1])
        def grow(idx,depth):
            counts=np.bincount(encoded[idx],minlength=len(self.classes_))
            node=dict(prob=counts/counts.sum(),n=len(idx),depth=depth,feature=None)
            if np.count_nonzero(counts)<=1 or depth>=self.max_depth:return node
            key=(self.min_samples_leaf,tuple(idx))
            if cache is not None and key in cache['splits']:split=cache['splits'][key]
            else:
                alternatives={} if cache is not None else None
                split=best_split(X,encoded,graph,idx,self.min_samples_leaf,self.tau,cache_answers=alternatives)
                if cache is not None:
                    for leaf,answer in alternatives.items():cache['splits'][(leaf,tuple(idx))]=answer
            if split is None or split[2]<=1e-12:return node
            j,t,gain=split;left=idx[X[idx,j]<=t];right=idx[X[idx,j]>t]
            assert min(len(left),len(right))>=self.min_samples_leaf
            node.update(feature=j,threshold=t,gain=gain)
            self.feature_importances_[j]+=len(idx)*gain
            node['left']=grow(left,depth+1);node['right']=grow(right,depth+1)
            return node
        self.root_=grow(np.arange(len(y)),0)
        if self.feature_importances_.sum()>0:self.feature_importances_/=self.feature_importances_.sum()
        return self

    def predict_proba(self,X):
        X=np.asarray(X,dtype=float)
        if X.ndim!=2 or X.shape[1]!=self.n_features_in_ or not np.isfinite(X).all():raise ValueError('Invalid prediction features')
        out=[]
        for x in X:
            node=self.root_
            while node['feature'] is not None:
                node=node['left'] if x[node['feature']]<=node['threshold'] else node['right']
            out.append(node['prob'])
        return np.asarray(out)

    def predict(self,X):return self.classes_[self.predict_proba(X).argmax(1)]

    def structure(self):
        stack=[self.root_];nodes=leaves=depth=0;selected=set()
        while stack:
            n=stack.pop();nodes+=1;depth=max(depth,n['depth'])
            if n['feature'] is None:leaves+=1
            else:selected.add(n['feature']);stack.extend([n['left'],n['right']])
        return dict(nodes=nodes,leaves=leaves,max_depth=depth,selected_features=sorted(selected))
