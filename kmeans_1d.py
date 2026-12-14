"""Deterministic one-dimensional Lloyd K-means with five K-means++ starts.

The RNG stream follows NumPy RandomState, restarted for each cluster count.
Double precision, no fast-math, variance-scaled stopping tolerance. Degenerate
empty-cluster cases fall back to sklearn instead of inventing a relocation.
This is a numerical backend for the AHDT paper reproduction, not a new tree.
"""
import numpy as np
from numba import njit


@njit(cache=True)
def _same_partition(a, b, k):
    mapping = np.full(k, -1)
    for i in range(len(a)):
        if mapping[a[i]] == -1:
            mapping[a[i]] = b[i]
        elif mapping[a[i]] != b[i]:
            return False
    return True


@njit(cache=True)
def _lloyd(x, initial, tolerance):
    n, k = len(x), len(initial)
    centers = initial.copy()
    old = np.full(n, -1)
    labels = np.zeros(n, dtype=np.int64)
    for iteration in range(300):
        sums = np.zeros(k)
        sizes = np.zeros(k, dtype=np.int64)
        same = True
        for i in range(n):
            best = 0
            distance = centers[0] * centers[0] - 2 * x[i] * centers[0]
            second_distance = np.inf
            for j in range(1, k):
                value = centers[j] * centers[j] - 2 * x[i] * centers[j]
                if value < distance:
                    second_distance=distance
                    distance, best = value, j
                elif value<second_distance:second_distance=value
            labels[i] = best
            if best != old[i]:same = False
            sums[best] += x[i]
            sizes[best] += 1
        if np.any(sizes == 0):
            return centers, labels, np.inf, False
        updated = sums / sizes
        shift = np.sum((updated - centers) ** 2)
        centers = updated
        if same or shift <= tolerance:
            break
        old[:] = labels
    inertia = 0.
    for i in range(n):
        best = 0
        distance = centers[0] * centers[0] - 2 * x[i] * centers[0]
        for j in range(1, k):
            value = centers[j] * centers[j] - 2 * x[i] * centers[j]
            if value < distance:distance, best = value, j
        labels[i] = best
        inertia += (x[i] - centers[best]) ** 2
    return centers, labels, inertia, True


@njit(cache=True)
def _five_starts(x, k, randoms):
    n = len(x)
    local_trials = 2 + int(np.log(k))
    tolerance = np.var(x) * 1e-4
    best_inertia = np.inf
    best_labels = np.zeros(n, dtype=np.int64)
    best_centers = np.zeros(k)
    for start in range(5):
        initial = np.empty(k)
        first = min(int(randoms[start, 0] * n), n - 1)
        initial[0] = x[first]
        closest = -2 * initial[0] * x
        closest += initial[0] * initial[0]
        closest += x * x
        closest = np.maximum(0., closest)
        cursor = 1
        for c in range(1, k):
            cumulative = np.cumsum(closest)
            potential = np.sum(closest)
            best_candidate_potential = np.inf
            selected = 0
            selected_distances = np.zeros(n)
            potentials=np.zeros(local_trials)
            candidates=np.zeros(local_trials,dtype=np.int64)
            for trial in range(local_trials):
                target = randoms[start, cursor] * potential
                cursor += 1
                candidate = min(np.searchsorted(cumulative, target), n - 1)
                distance = -2 * x[candidate] * x
                distance += x[candidate] * x[candidate]
                distance += x * x
                distance = np.maximum(0., distance)
                distance = np.minimum(closest, distance)
                value = np.sum(distance)
                potentials[trial]=value;candidates[trial]=candidate
                if value < best_candidate_potential:
                    best_candidate_potential = value
                    selected = candidate
                    selected_distances = distance
            for trial in range(local_trials):
                if abs(x[candidates[trial]]-x[selected])>1e-12 and abs(potentials[trial]-best_candidate_potential)<=1e-10*max(1.,best_candidate_potential):
                    return initial,np.zeros(n,dtype=np.int64),False
            initial[c] = x[selected]
            closest = selected_distances
        centers, labels, inertia, valid = _lloyd(x, initial, tolerance)
        if not valid:
            return centers, labels, False
        if start>0 and abs(inertia-best_inertia)<=1e-10*max(1.,best_inertia) and not _same_partition(labels,best_labels,k):
            return centers,labels,False
        if start == 0 or (inertia < best_inertia and not _same_partition(labels, best_labels, k)):
            best_centers = centers.copy()
            best_labels = labels.copy()
            best_inertia = inertia
    return best_centers, best_labels, True


def fit_kmeans_1d(values, k, seed=42):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or not np.isfinite(values).all() or not 2 <= k <= len(np.unique(values)):
        raise ValueError('Invalid finite one-dimensional K-means input')
    mean = values.mean()
    centered = np.ascontiguousarray(values - mean)
    trials = 2 + int(np.log(k))
    randoms = np.random.RandomState(seed).random_sample((5, 1 + (k - 1) * trials))
    centers, labels, valid = _five_starts(centered, k, randoms)
    if not valid:
        from sklearn.cluster import KMeans
        native = KMeans(n_clusters=k, init='k-means++', n_init=5, random_state=seed, tol=1e-4, max_iter=300).fit(values[:, None])
        return native.cluster_centers_[:, 0], native.labels_
    return centers + mean, labels


def refine_kmeans_1d(values, initial_centers, seed=42):
    values = np.asarray(values, dtype=float)
    initial_centers = np.asarray(initial_centers, dtype=float)
    mean = values.mean()
    centers, labels, _, valid = _lloyd(np.ascontiguousarray(values - mean),
                                      initial_centers - mean, np.var(values) * 1e-4)
    if not valid:
        from sklearn.cluster import KMeans
        model = KMeans(n_clusters=len(initial_centers), init=initial_centers[:, None],
                       n_init=1, random_state=seed, tol=1e-4, max_iter=300).fit(values[:, None])
        return model.cluster_centers_[:, 0], model.labels_
    return centers + mean, labels


@njit(cache=True)
def _absolute_silhouette_sorted(values, labels, order, k):
    counts = np.zeros(k, dtype=np.int64)
    totals = np.zeros(k)
    for i in range(len(values)):
        counts[labels[i]] += 1
        totals[labels[i]] += values[i]
    before_counts = np.zeros(k, dtype=np.int64)
    before_sums = np.zeros(k)
    scores = np.zeros(len(values))
    for i in order:
        x = values[i]
        own = labels[i]
        if counts[own] > 1:
            within = 0.
            between = np.inf
            for c in range(k):
                distance = x * before_counts[c] - before_sums[c]
                distance += totals[c] - before_sums[c] - x * (counts[c] - before_counts[c])
                distance = max(0., distance)
                if c == own:
                    within = distance / (counts[c] - 1)
                elif counts[c] > 0:
                    between = min(between, distance / counts[c])
            denominator = max(within, between)
            if denominator > 0 and np.isfinite(between):
                scores[i] = abs(between - within) / denominator
        before_counts[own] += 1
        before_sums[own] += x
    return scores


def absolute_silhouette(values, labels):
    values = np.asarray(values, dtype=float)
    _, labels = np.unique(labels, return_inverse=True)
    if values.ndim != 1 or len(values) != len(labels) or not np.isfinite(values).all():
        raise ValueError('Invalid silhouette input')
    if not 2 <= len(np.unique(labels)) < len(values):
        raise ValueError('Silhouette requires two through n-1 clusters')
    return _absolute_silhouette_sorted(values, labels, np.argsort(values, kind='stable'), len(np.unique(labels)))


@njit(cache=True)
def _repair_compiled(x, labels):
    labels=labels.copy()
    for iteration in range(11):
        k=int(labels.max())+1
        counts=np.zeros(k,dtype=np.int64);sums=np.zeros(k)
        for i in range(len(x)):
            counts[labels[i]]+=1;sums[labels[i]]+=x[i]
        present=np.flatnonzero(counts)
        if len(present)<2:
            return np.array([x.mean()]),np.zeros(len(x),dtype=np.int64),True
        singles=np.flatnonzero(counts==1)
        if not len(singles):
            centers=sums[present]/counts[present]
            mapping=np.full(k,-1,dtype=np.int64)
            for c in range(len(present)):mapping[present[c]]=c
            return centers,mapping[labels],True
        for c in singles:
            # A previous merge may have made this cluster non-singleton.
            if counts[c]!=1:continue
            value=sums[c]
            target=-1;best=np.inf
            for other in range(k):
                if other==c or counts[other]==0:continue
                distance=abs(sums[other]/counts[other]-value)
                if distance<best:best=distance;target=other
            if target<0:return np.array([x.mean()]),np.zeros(len(x),dtype=np.int64),True
            for i in range(len(x)):
                if labels[i]==c:labels[i]=target
            counts[target]+=counts[c];sums[target]+=sums[c]
            counts[c]=0;sums[c]=0.
        present=np.flatnonzero(counts)
        if len(present)<2:return np.array([x.mean()]),np.zeros(len(x),dtype=np.int64),True
        initial=sums[present]/counts[present]
        _,labels,_,valid=_lloyd(x,initial,np.var(x)*1e-4)
        if not valid:return initial,labels,False
    return np.empty(0),labels,False


@njit(cache=True)
def _discretize_columns(columns, randoms, k_max):
    p,n=columns.shape
    out=np.zeros((n,p),dtype=np.int16)
    centers_out=np.zeros((p,k_max))
    sizes=np.zeros(p,dtype=np.int64)
    for j in range(p):
        values=columns[j];offset=values.mean();x=values-offset
        unique=np.unique(x)
        if len(unique)==1:
            centers_out[j,0]=offset;sizes[j]=1;continue
        if n<3:
            sizes[j]=len(unique);centers_out[j,:len(unique)]=unique+offset
            for i in range(n):out[i,j]=np.argmin(np.abs(unique-x[i]))
            continue
        best=-np.inf;chosen=np.array([x.mean()]);valid=True
        order=np.argsort(x)
        for k in range(2,min(k_max,len(unique),n-1)+1):
            _,labels,ok=_five_starts(x,k,randoms[k])
            if not ok:valid=False;break
            centers,labels,ok=_repair_compiled(x,labels)
            if not ok:valid=False;break
            count=len(centers)
            if count<2 or count>=n:continue
            score=_absolute_silhouette_sorted(x,labels,order,count).mean()
            if score>best:best=score;chosen=centers.copy()
        if not valid:
            sizes[j]=-1;continue
        sizes[j]=len(chosen);centers_out[j,:len(chosen)]=chosen+offset
        for i in range(n):out[i,j]=np.argmin(np.abs(chosen-x[i]))
    return out,centers_out,sizes


def discretize_columns(X, seed=42, k_max=10):
    if k_max<2 or k_max>10:raise ValueError('Cluster budget must be between two and ten')
    randoms=np.zeros((k_max+1,5,1+(k_max-1)*(2+int(np.log(k_max)))))
    for k in range(2,k_max+1):
        count=1+(k-1)*(2+int(np.log(k)))
        randoms[k,:,:count]=np.random.RandomState(seed).random_sample((5,count))
    return _discretize_columns(np.ascontiguousarray(np.asarray(X,dtype=float).T),randoms,k_max)
