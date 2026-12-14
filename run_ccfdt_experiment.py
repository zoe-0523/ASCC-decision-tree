"""Fresh CCFDT nested-CV experiment on the same 225 outer splits.

Within an inner training subset, graph and split-score caches can be reused
across the four depth/leaf configurations. Final outer fits and repeat fits
are uncached. Every preprocessing operation is fitted on training data.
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
from ccfdt import CCFDT
from six_metrics import probability_metrics
from study_contract import EXECUTIONS

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'source'))
import run_research as rr


def fit_once(params,X,y,T,cache=None):
    start=time.perf_counter()
    imputer=SimpleImputer(strategy='median',keep_empty_features=True);scaler=StandardScaler()
    A=scaler.fit_transform(imputer.fit_transform(X))
    model=CCFDT(**params,n_neighbors=32,tau=.5).fit(A,y,cache=cache)
    fit_seconds=time.perf_counter()-start
    start=time.perf_counter();B=scaler.transform(imputer.transform(T));prob=model.predict_proba(B)
    predict_seconds=time.perf_counter()-start
    aligned=np.zeros((len(T),len(np.unique(y))));aligned[:,model.classes_.astype(int)]=prob
    assert np.isfinite(aligned).all() and np.allclose(aligned.sum(1),1,rtol=0,atol=1e-12)
    return aligned,dict(fit_seconds=fit_seconds,predict_seconds=predict_seconds,
        bandwidth_gamma=model.gamma_,**model.structure())


def one_split(execution,meta,repeat,fold,source_hash):
    assert hashlib.sha256((ROOT/'source/ccfdt.py').read_bytes()).hexdigest()==source_hash
    target=ROOT/'executions'/execution;rr.ROOT=target
    path=target/'results/literature'/f"{meta['dataset']}__r{repeat}f{fold}__CCFDT.json"
    if path.exists():
        saved=json.loads(path.read_text());assert saved['implementation_sha256']==source_hash and saved['data_sha256']==meta['sha256']
        return
    X,y,classes=rr.load_data(meta);splits=rr.splitfile(meta,X,y)
    s=next(s for s in splits if s['repeat']==repeat and s['fold']==fold)
    train,test=np.array(s['train']),np.array(s['test'])
    start=time.perf_counter();trials=[];caches=[{} for _ in s['inner']]
    for params in rr.grid('ID3-cont'):
        scores=[]
        for index,inner in enumerate(s['inner']):
            a,b=np.array(inner['train']),np.array(inner['validation'])
            prob,_=fit_once(params,X[a],y[a],X[b],cache=caches[index])
            score=rr.metrics(y[b],prob)['f1_macro'];independent=probability_metrics(y[b],prob)['f1_macro']
            assert abs(score-independent)<1e-12;scores.append(score)
        trials.append(dict(params=params,inner_scores=scores,mean=float(np.mean(scores))))
    tuning_seconds=time.perf_counter()-start
    best=trials[int(np.argmax([r['mean'] for r in trials]))]['params']
    prob,details=fit_once(best,X[train],y[train],X[test])
    again,_=fit_once(best,X[train],y[train],X[test]);error=float(abs(prob-again).max())
    assert error==0.
    values=rr.metrics(y[test],prob);values.update(probability_metrics(y[test],prob))
    rr.dump(path,dict(dataset=meta['dataset'],model='CCFDT',execution=execution,repeat=repeat,fold=fold,
        seed=s['seed']+fold,test_indices=test.tolist(),y_true=y[test].tolist(),classes=classes.tolist(),
        probabilities=prob.tolist(),params=best,tuning=trials,tuning_seconds=tuning_seconds,
        metrics=values,repeat_probability_errors=[error],data_sha256=meta['sha256'],
        implementation_sha256=source_hash,
        implementation='paper equations 1-10; fixed root 32-neighbor graph retained in children; tau=.5',
        reproduction_conventions='training median positive kNN distance for unspecified automatic Gaussian bandwidth; common four depth/leaf configurations; empirical leaf probabilities',
        tuning_cache='only same inner training subset, keyed by exact training features and labels; no final-fit cache',**details))
    print('NEW_CCFDT_FIT',execution,meta['dataset'],repeat,fold,'accuracy',round(values['accuracy'],5),'macro_F1',round(values['f1_macro'],5),flush=True)


def main(jobs):
    if jobs<1 or not __debug__:raise ValueError('Positive jobs and enabled assertions required')
    inventory=json.loads((ROOT/'results/data_inventory.json').read_text())
    source_hash=hashlib.sha256((ROOT/'source/ccfdt.py').read_bytes()).hexdigest()
    status=ROOT/'private/ccfdt_execution_status.json'
    for execution in EXECUTIONS:
        for item in inventory:
            data=ROOT/'executions'/execution/'data'/item['file']
            assert hashlib.sha256(data.read_bytes()).hexdigest()==item['sha256']
        rr.dump(status,dict(status='RUNNING',execution=execution,implementation_sha256=source_hash,
                            completed_full_requested_algorithm_executions=0))
        print('CCFDT_EXPERIMENT_START',execution,'225 outer folds; four inner configurations',flush=True)
        Parallel(n_jobs=jobs)(delayed(one_split)(execution,meta,repeat,fold,source_hash)
            for meta in inventory for repeat in range(3) for fold in range(5))
        files=list((ROOT/'executions'/execution/'results/literature').glob('*__CCFDT.json'));assert len(files)==225
        print('CCFDT_EXPERIMENT_COMPLETE',execution,'records',len(files),flush=True)
    rr.dump(status,dict(status='COMPLETED',full_executions=len(EXECUTIONS),outer_records_per_execution=225,
        completed_full_requested_algorithm_executions=0))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--jobs',type=int,default=2)
    main(parser.parse_args().jobs)
