"""Dataset-level statistics; software executions are never pooled as samples.

Primary family: ASCC-versus-baseline Macro-F1 comparisons, Holm .05.
Other metrics receive separate exploratory families, not additional primary
claims. Ties use the same 1e-12 score tolerance as the comparison tables.
Wilcoxon p-values enumerate all 2**m signs of nonzero tied average ranks.
Nemenyi uses the studentized-range quantile divided by sqrt(2).
"""
import numpy as np
from scipy.stats import rankdata,chi2,studentized_range

TOLERANCE=1e-12


def tied_ranks(scores):
    scores=np.asarray(scores,dtype=float)
    if scores.ndim!=1 or not len(scores) or not np.isfinite(scores).all():
        raise ValueError('Finite one-dimensional scores required')
    order=np.argsort(-scores,kind='stable');ranks=np.empty(len(scores))
    start=0
    while start<len(order):
        stop=start+1
        while stop<len(order) and abs(scores[order[stop]]-scores[order[start]])<=TOLERANCE:stop+=1
        ranks[order[start:stop]]=(start+1+stop)/2
        start=stop
    return ranks


def exact_paired_wilcoxon(differences):
    values=np.asarray(differences,dtype=float)
    if values.ndim!=1 or not np.isfinite(values).all():raise ValueError('Finite paired differences required')
    values=values[abs(values)>TOLERANCE]
    if not len(values):return dict(p_value=1.,rank_biserial=0.,n_nonzero=0,w_plus=0.,w_minus=0.)
    if len(values)>20:raise ValueError('Exact enumeration is intended for at most twenty datasets')
    # Rank absolute differences with the declared tolerance, from smallest up.
    ranks=tied_ranks(-abs(values))
    total=ranks.sum();plus=ranks[values>0].sum();minus=total-plus
    sums=np.array([0.])
    for rank in ranks:sums=np.r_[sums,sums+rank]
    observed=abs(plus-total/2)
    p=float(np.mean(abs(sums-total/2)>=observed-TOLERANCE))
    return dict(p_value=p,rank_biserial=float((plus-minus)/total),n_nonzero=len(values),
                w_plus=float(plus),w_minus=float(minus))


def holm_adjust(p_values):
    values=np.asarray(p_values,dtype=float)
    if values.ndim!=1 or not np.isfinite(values).all() or np.any(values<0) or np.any(values>1):
        raise ValueError('P-values must be finite numbers from zero to one')
    order=np.argsort(values,kind='stable');ordered=values[order]
    corrected=np.minimum(1.,np.maximum.accumulate(ordered*np.arange(len(values),0,-1)))
    result=np.empty(len(values));result[order]=corrected
    return result


def friedman_nemenyi(matrix,alpha=.05):
    matrix=np.asarray(matrix,dtype=float)
    if matrix.ndim!=2 or min(matrix.shape)<2 or not np.isfinite(matrix).all() or not 0<alpha<1:
        raise ValueError('Finite dataset-by-method matrix and valid alpha required')
    n,k=matrix.shape;ranks=np.array([tied_ranks(row) for row in matrix])
    means=ranks.mean(axis=0)
    correction=0.
    for row in ranks:
        _,counts=np.unique(row,return_counts=True);correction+=np.sum(counts**3-counts)
    correction=1-correction/(n*(k**3-k))
    statistic=0. if correction<=0 else max(0.,(12*n/(k*(k+1))*np.sum(means**2)-3*n*(k+1))/correction)
    p=float(chi2.sf(statistic,k-1))
    rank_scale=np.sqrt(k*(k+1)/(6*n))
    critical=float(studentized_range.ppf(1-alpha,k,np.inf)/np.sqrt(2)*rank_scale)
    pairwise=studentized_range.sf(abs(means[:,None]-means[None,:])/rank_scale*np.sqrt(2),k,np.inf)
    return dict(friedman_statistic=float(statistic),friedman_p=p,alpha=alpha,
                n_datasets=n,n_methods=k,mean_ranks=means,ranks=ranks,
                nemenyi_critical_difference=critical,nemenyi_p_values=pairwise)


def dataset_bootstrap_mean_interval(differences,seed=20261126,resamples=10000):
    values=np.asarray(differences,dtype=float)
    if values.ndim!=1 or not len(values) or not np.isfinite(values).all():raise ValueError('Finite dataset differences required')
    rng=np.random.default_rng(seed);means=values[rng.integers(len(values),size=(resamples,len(values)))].mean(axis=1)
    low,high=np.quantile(means,[.025,.975],method='linear')
    return float(low),float(high)


def best_middle_worst(matrix):
    matrix=np.asarray(matrix,dtype=float)
    if matrix.ndim!=2 or not np.isfinite(matrix).all():raise ValueError('Finite score matrix required')
    best=np.isclose(matrix,matrix.max(axis=1,keepdims=True),rtol=0,atol=TOLERANCE)
    worst=(~best)&np.isclose(matrix,matrix.min(axis=1,keepdims=True),rtol=0,atol=TOLERANCE)
    middle=~best&~worst
    # All-tied datasets count as best for every method, not simultaneously worst.
    result=dict(best=best.sum(axis=0),middle=middle.sum(axis=0),worst=worst.sum(axis=0))
    assert np.all(result['best']+result['middle']+result['worst']==matrix.shape[0])
    return result
