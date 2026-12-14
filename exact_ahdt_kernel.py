"""Equivalent one-dimensional NumPy/sklearn numerical kernels, pinned to validated versions."""
import ctypes,glob
from pathlib import Path
import numpy as np
import sklearn
if np.__version__!="2.3.5" or sklearn.__version__!="1.8.0":
    raise ImportError("Validated exact kernels require NumPy 2.3.5 and sklearn 1.8.0")
from numba import njit

library_path=glob.glob(str(Path(np.__file__).parent.parent/'numpy.libs/*openblas*'))[0]
_library=ctypes.CDLL(library_path)
_ddot=_library.scipy_cblas_ddot64_
_gemv=_library.scipy_cblas_dgemv64_
_I=ctypes.c_longlong;_P=ctypes.POINTER(ctypes.c_double)
_ddot.argtypes=[_I,_P,_I,_P,_I];_ddot.restype=ctypes.c_double
_gemv.argtypes=[ctypes.c_int,ctypes.c_int,_I,_I,ctypes.c_double,_P,_I,_P,_I,ctypes.c_double,_P,_I]
_gemv.restype=None


@njit
def initial_centers(x,first,randoms,kmax):
    n=len(x);weights=np.ones(n);norms=x*x
    result=np.zeros((kmax+1,5,kmax))
    for k in range(2,kmax+1):
        trials=2+int(np.log(k))
        for start in range(5):
            chosen=int(first[k,start]);result[k,start,0]=x[chosen]
            closest=np.maximum(-2*x[chosen]*x+norms[chosen]+norms,0.)
            pot=_ddot(n,closest.ctypes,1,weights.ctypes,1)
            for c in range(1,k):
                cumulative=np.cumsum(closest)
                candidates=np.empty(trials,dtype=np.int64)
                distance=np.empty((trials,n))
                for t in range(trials):
                    candidate=min(np.searchsorted(cumulative,randoms[k,start,c-1,t]*pot),n-1)
                    candidates[t]=candidate
                    for i in range(n):
                        d=-2*x[candidate]*x[i]
                        d+=norms[candidate];d+=norms[i]
                        distance[t,i]=min(closest[i],max(d,0.))
                potentials=np.empty(trials)
                _gemv(101,111,trials,n,1.,distance.ctypes,n,weights.ctypes,1,0.,potentials.ctypes,1)
                selected=np.argmin(potentials);pot=potentials[selected]
                closest=distance[selected].copy()
                result[k,start,c]=x[candidates[selected]]
    return result


def streams(n,kmax=10,seed=42):
    first=np.zeros((kmax+1,5),dtype=np.int64)
    randoms=np.zeros((kmax+1,5,kmax-1,4))
    for k in range(2,kmax+1):
        rng=np.random.RandomState(seed);trials=2+int(np.log(k))
        for start in range(5):
            first[k,start]=rng.choice(n,p=np.ones(n)/n)
            randoms[k,start,:k-1,:trials]=rng.uniform(size=(k-1,trials))
    return first,randoms




import ctypes
import numpy as np
from numba import njit
from numba.extending import get_cython_function_address


_P=ctypes.POINTER(ctypes.c_double);_I=ctypes.c_int;_D=ctypes.c_double
_gemm_type=ctypes.CFUNCTYPE(None,_I,_I,_I,_I,_I,_I,_D,_P,_I,_P,_I,_D,_P,_I)
_gemm=_gemm_type(get_cython_function_address('sklearn.utils._cython_blas','__pyx_fuse_1_gemm'))


@njit
def pair_sum(a):
    n=len(a)
    if n<8:
        result=-0.
        for x in a:result+=x
        return result
    if n<=128:
        r=a[:8].copy();i=8
        while i<n-(n%8):
            for j in range(8):r[j]+=a[i+j]
            i+=8
        result=((r[0]+r[1])+(r[2]+r[3]))+((r[4]+r[5])+(r[6]+r[7]))
        while i<n:result+=a[i];i+=1
        return result
    half=n//2;half-=half%8
    return pair_sum(a[:half])+pair_sum(a[half:])


@njit
def same_partition(a,b,k):
    mapping=np.full(k,-1)
    for i in range(len(a)):
        if mapping[a[i]]<0:mapping[a[i]]=b[i]
        elif mapping[a[i]]!=b[i]:return False
    return True


@njit
def assign(x,centers):
    n=len(x);k=len(centers);dist=np.empty((n,k))
    for i in range(n):
        for j in range(k):dist[i,j]=centers[j]*centers[j]
    _gemm(0,110,116,n,k,1,-2.,x.ctypes,1,centers.ctypes,1,1.,dist.ctypes,k)
    labels=np.empty(n,dtype=np.int64)
    for i in range(n):
        best=0
        for j in range(1,k):
            if dist[i,j]<dist[i,best]:best=j
        labels[i]=best
    return labels


@njit
def lloyd(x,initial,tolerance):
    k=len(initial);centers=initial.copy();old=np.full(len(x),-1)
    for iteration in range(300):
        labels=assign(x,centers);sums=np.zeros(k);sizes=np.zeros(k)
        for i in range(len(x)):sums[labels[i]]+=x[i];sizes[labels[i]]+=1.
        if np.any(sizes==0):return centers,labels,np.inf,False
        updated=np.empty(k);shifts=np.empty(k)
        for j in range(k):
            updated[j]=sums[j]*(1./sizes[j])
            delta=updated[j]-centers[j]
            shift=np.sqrt(delta*delta);shifts[j]=shift*shift
        strict=np.all(labels==old);centers=updated
        if strict or pair_sum(shifts)<=tolerance:break
        old=labels.copy()
    labels=assign(x,centers);inertia=0.
    for i in range(len(x)):
        difference=x[i]-centers[labels[i]];inertia+=difference*difference
    return centers,labels,inertia,True


@njit
def label_mean(values,labels,label):
    selected=np.empty(len(values));count=0
    for i in range(len(values)):
        if labels[i]==label:selected[count]=values[i];count+=1
    return pair_sum(selected[:count])/count


@njit
def repair(values,labels,mean,tolerance):
    labels=labels.copy()
    for _ in range(11):
        names=np.unique(labels);counts=np.zeros(len(names),dtype=np.int64)
        centers=np.empty(len(names))
        for j in range(len(names)):
            counts[j]=np.sum(labels==names[j]);centers[j]=label_mean(values,labels,names[j])
        if len(names)<2:return np.array([pair_sum(values)/len(values)]),np.zeros(len(values),dtype=np.int64),True
        singles=names[counts==1]
        if len(singles)==0:
            for i in range(len(labels)):
                for j in range(len(names)):
                    if labels[i]==names[j]:labels[i]=j;break
            return centers,labels,True
        for singleton in singles:
            present=np.unique(labels)
            if len(present)<2:break
            indices=np.flatnonzero(labels==singleton)
            if len(indices)!=1:continue
            point=values[indices[0]];best=np.inf;target=-1
            for name in present:
                if name==singleton:continue
                distance=abs(label_mean(values,labels,name)-point)
                if distance<best:best=distance;target=name
            for i in range(len(labels)):
                if labels[i]==singleton:labels[i]=target
        present=np.unique(labels)
        if len(present)<2:return np.array([pair_sum(values)/len(values)]),np.zeros(len(values),dtype=np.int64),True
        initial=np.empty(len(present))
        for j in range(len(present)):initial[j]=label_mean(values,labels,present[j])-mean
        _,labels,_,valid=lloyd(np.ascontiguousarray(values-mean),initial,tolerance)
        if not valid:return initial,labels,False
    return np.empty(0),labels,False


@njit
def distances(values):
    n=len(values);D=np.empty((n,n))
    for i in range(n):
        for j in range(n):
            distance=-2*values[i]*values[j]
            distance+=values[i]*values[i];distance+=values[j]*values[j]
            D[i,j]=np.sqrt(max(distance,0.)) if i!=j else 0.
    return D


@njit
def score(D,labels,k):
    counts=np.zeros(k,dtype=np.int64)
    for label in labels:counts[label]+=1
    scores=np.empty(len(labels))
    for i in range(len(labels)):
        totals=np.zeros(k)
        for j in range(len(labels)):totals[labels[j]]+=D[i,j]
        a=totals[labels[i]]/(counts[labels[i]]-1);b=np.inf
        for c in range(k):
            if c!=labels[i]:b=min(b,totals[c]/counts[c])
        denominator=max(a,b)
        scores[i]=abs((b-a)/denominator) if denominator>0 else 0.
    return pair_sum(scores)/len(scores)


@njit
def discretize_core(columns,means,tolerances,first,randoms,kmax):
    p,n=columns.shape;out=np.empty((n,p),dtype=np.int16)
    centers_out=np.zeros((p,kmax));sizes=np.empty(p,dtype=np.int64)
    for j in range(p):
        values=columns[j];unique=np.unique(values)
        if len(unique)==1:
            out[:,j]=0;centers_out[j,0]=values[0];sizes[j]=1;continue
        if n<3:
            for i in range(n):out[i,j]=np.searchsorted(unique,values[i])
            centers_out[j,:len(unique)]=unique;sizes[j]=len(unique);continue
        x=np.ascontiguousarray(values-means[j]);maximum=min(kmax,len(unique),n-1)
        inits=initial_centers(x,first,randoms,maximum);D=distances(values)
        chosen=np.array([means[j]]);best=-np.inf;valid=True
        for k in range(2,maximum+1):
            best_inertia=np.inf;best_labels=np.zeros(n,dtype=np.int64)
            for start in range(5):
                _,labels,inertia,ok=lloyd(x,inits[k,start,:k].copy(),tolerances[j])
                if not ok:valid=False;break
                if start==0 or (inertia<best_inertia and not same_partition(labels,best_labels,k)):
                    best_labels=labels.copy();best_inertia=inertia
            if not valid:break
            centers,labels,ok=repair(values,best_labels,means[j],tolerances[j])
            if not ok:valid=False;break
            count=len(centers)
            if count<2 or count>=n:continue
            current=score(D,labels,count)
            if current>best:best=current;chosen=centers.copy()
        if not valid:sizes[j]=-1;continue
        sizes[j]=len(chosen);centers_out[j,:len(chosen)]=chosen
        for i in range(n):out[i,j]=np.argmin(np.abs(values[i]-chosen))
    return out,centers_out,sizes


def discretize(X,seed=42,k_max=10):
    from sklearn.cluster._kmeans import _tolerance
    from ahdt import AdaptiveDiscretizer
    X=np.asarray(X,dtype=float);columns=np.ascontiguousarray(X.T)
    means=np.array([v.mean() for v in columns]);tolerances=np.array([_tolerance(v[:,None],1e-4) for v in columns])
    first,randoms=streams(len(X),k_max,seed)
    out,padded,sizes=discretize_core(columns,means,tolerances,first,randoms,k_max)
    centers=[];fallback=[]
    for j,count in enumerate(sizes):
        if count<0:
            model=AdaptiveDiscretizer(seed=seed,k_max=k_max)
            out[:,j]=model.fit_transform(X[:,j:j+1])[:,0];centers.append(model.centers_[0]);fallback.append(j)
        else:centers.append(padded[j,:count].copy())
    return out,centers,fallback


