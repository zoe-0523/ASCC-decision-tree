"""Accepted EWDT reproduction executions, with a locked high-dimensional convention.

Weights are mapped through squared SVD loadings to original attributes. This
choice is fixed before outer-test evaluation and is not author-code equivalence.
All input columns are retained; three-quantile bin edges are training fitted.
"""
from pathlib import Path
import argparse,hashlib,json,os,sys,time
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
import numpy as np
from joblib import Parallel,delayed
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from ewdt import EWDT
from six_metrics import probability_metrics
from study_contract import EXECUTIONS,require_algorithms

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'source'))
import run_research as rr


def fit_once(params,X,y,T,cache=None):
    start=time.perf_counter()
    imp=SimpleImputer(strategy='median',keep_empty_features=True);scaler=StandardScaler()
    A=scaler.fit_transform(imp.fit_transform(X));model=EWDT(**params).fit(A,y,cache=cache)
    fit_seconds=time.perf_counter()-start
    start=time.perf_counter();B=scaler.transform(imp.transform(T));raw=model.predict_proba(B)
    prob=np.zeros((len(T),len(np.unique(y))));prob[:,model.classes_.astype(int)]=raw
    predict_seconds=time.perf_counter()-start
    assert np.isfinite(prob).all() and np.allclose(prob.sum(axis=1),1,rtol=0,atol=1e-12)
    return prob,dict(fit_seconds=fit_seconds,predict_seconds=predict_seconds,training_input_features=X.shape[1],**model.structure())


def one_split(execution,meta,repeat,fold,source_hash):
    assert hashlib.sha256((ROOT/'source/ewdt.py').read_bytes()).hexdigest()==source_hash
    root=ROOT/'executions'/execution;rr.ROOT=root
    path=root/'results/literature'/f"{meta['dataset']}__r{repeat}f{fold}__EWDT.json"
    if path.exists():
        row=json.loads(path.read_text());assert row['implementation_sha256']==source_hash and row['data_sha256']==meta['sha256']
        return
    assert hashlib.sha256((root/'data'/meta['file']).read_bytes()).hexdigest()==meta['sha256']
    X,y,classes=rr.load_data(meta);splits=rr.splitfile(meta,X,y)
    split=next(s for s in splits if s['repeat']==repeat and s['fold']==fold)
    train,test=np.array(split['train']),np.array(split['test'])
    start=time.perf_counter();trials=[];caches=[{} for _ in split['inner']]
    for params in rr.grid('ID3-cont'):
        scores=[]
        for i,inner in enumerate(split['inner']):
            a,b=np.array(inner['train']),np.array(inner['validation'])
            prob,_=fit_once(params,X[a],y[a],X[b],cache=caches[i])
            value=rr.metrics(y[b],prob)['f1_macro']
            assert abs(value-probability_metrics(y[b],prob)['f1_macro'])<1e-12;scores.append(value)
        trials.append(dict(params=params,inner_scores=scores,mean=float(np.mean(scores))))
    tuning_seconds=time.perf_counter()-start
    params=trials[int(np.argmax([t['mean'] for t in trials]))]['params']
    prob,detail=fit_once(params,X[train],y[train],X[test]);again,_=fit_once(params,X[train],y[train],X[test])
    error=float(abs(prob-again).max());assert error==0.
    values={**rr.metrics(y[test],prob),**probability_metrics(y[test],prob)}
    rr.dump(path,dict(dataset=meta['dataset'],execution=execution,model='EWDT',repeat=repeat,fold=fold,
        seed=split['seed']+fold,test_indices=test.tolist(),y_true=y[test].tolist(),classes=classes.tolist(),
        probabilities=prob.tolist(),params=params,tuning=trials,tuning_seconds=tuning_seconds,metrics=values,
        repeat_probability_errors=[error],data_sha256=meta['sha256'],implementation_sha256=source_hash,
        implementation='EWDT paper-based high-dimensional reproduction with explicit component-to-attribute mapping',
        reproduction_conventions='w_j=sum_r sigma_r*V[r,j]^2/sum_r sigma_r; node-centered SVD on remaining original attributes; w_j*information_gain/split_information; training-only three-quantile bins; common four depth/leaf configurations',
        author_code_equivalence_claimed=False,execution_type='fresh nested-CV selection and independently refitted duplicate outer pipelines',**detail))
    print('NEW_EWDT_FIT',execution,meta['dataset'],repeat,fold,'accuracy',round(values['accuracy'],5),
          'macro_F1',round(values['f1_macro'],5),flush=True)


def main(jobs):
    if jobs<1 or not __debug__:raise ValueError('Positive jobs and assertions required')
    require_algorithms(['EWDT']);inventory=json.loads((ROOT/'results/data_inventory.json').read_text())
    sha=hashlib.sha256((ROOT/'source/ewdt.py').read_bytes()).hexdigest()
    lock=ROOT/'private/ewdt_implementation_lock.json'
    if lock.exists():assert json.loads(lock.read_text())['sha256']==sha
    else:rr.dump(lock,dict(sha256=sha,protocol='explicit spectral-loading high-dimensional reproduction; not author-code equivalence'))
    for execution in EXECUTIONS:
        rr.dump(ROOT/'private/ewdt_execution_status.json',dict(status='RUNNING',execution=execution,
                   implementation_sha256=sha,outer_records_per_execution=225,full_requested_algorithm_executions_completed=0))
        print('EWDT_REPRODUCTION_START',execution,'fifteen full datasets; four inner configurations',flush=True)
        Parallel(n_jobs=jobs)(delayed(one_split)(execution,m,r,f,sha)
            for m in inventory for r in range(3) for f in range(5))
        assert len(list((ROOT/'executions'/execution/'results/literature').glob('*__EWDT.json')))==225
    rr.dump(ROOT/'private/ewdt_execution_status.json',dict(status='COMPLETED',executions=len(EXECUTIONS),
         outer_records_per_execution=225,full_requested_algorithm_executions_completed=0))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--jobs',type=int,default=1)
    main(parser.parse_args().jobs)
