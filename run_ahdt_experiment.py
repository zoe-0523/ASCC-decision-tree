"""Accepted AHDT paper-reproduction executions on all input features.

The four-configuration budget includes the paper's depth=8, minimum split=20.
Only identical inner-training preprocessing is reused across configurations.
Outer final and duplicate pipelines are independently refitted from raw data.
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
from ahdt import AHDT
from exact_ahdt_preprocess import build_discretizer
from six_metrics import probability_metrics
from study_contract import EXECUTIONS,require_algorithms

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'source'))
import run_research as rr
GRID=[dict(max_depth=d,min_samples_split=s) for d in [5,8] for s in [10,20]]


def source_hashes():
    return {name:hashlib.sha256((ROOT/'source'/name).read_bytes()).hexdigest()
            for name in ['ahdt.py','preprocessing_checkpoint.py','exact_ahdt_kernel.py','exact_ahdt_preprocess.py']}


def available_workers(requested):
    """Increase independent outer fits as the other real training stages finish.

    This changes scheduling only. Numerical kernels, seeds and all full-feature
    model fits remain frozen. At most six AHDT workers limit peak memory.
    """
    limit=min(requested,6);reserve=0
    def running(name):
        path=ROOT/'private'/name
        return path.exists() and json.loads(path.read_text()).get('status')=='RUNNING'
    if running('ccfdt_execution_status.json'):reserve+=2
    if running('fourth_shared_execution_status.json'):reserve+=3
    if running('fourth_ccfdt_execution_status.json'):reserve+=2
    if running('ascc_experiments_status.json'):reserve+=1
    if running('j48_feature_metadata_execution_status.json'):reserve+=1
    if running('robustness_execution_status.json'):reserve+=1
    try:cores=len(os.sched_getaffinity(0))
    except AttributeError:cores=os.cpu_count() or 1
    limit=min(limit,cores)
    return max(1,min(limit,max(3,cores-reserve)))


def fit_once(params,X,y,T,cache=None,checkpoint_path=None):
    start=time.perf_counter()
    key=hashlib.sha256(np.ascontiguousarray(X).tobytes()+np.ascontiguousarray(y).tobytes()).hexdigest()
    if cache is not None and 'training_key' in cache:
        assert cache['training_key']==key
        imp,scaler,A,discretizer,Z=cache['preprocessing']
    else:
        imp=SimpleImputer(strategy='median',keep_empty_features=True);scaler=StandardScaler()
        A=scaler.fit_transform(imp.fit_transform(X))
        def progress(done,total):
            print('AHDT_PREPROCESSING',checkpoint_path,done,'/',total,flush=True)
        discretizer=build_discretizer(seed=42,backend='sklearn',checkpoint_path=checkpoint_path,
                                      on_checkpoint=progress if checkpoint_path is not None else None)
        Z=discretizer.fit_transform(A)
        if cache is not None:cache.update(training_key=key,preprocessing=(imp,scaler,A,discretizer,Z))
    model=AHDT(**params,seed=42).fit(A,y,discretized=(discretizer,Z))
    fit_seconds=time.perf_counter()-start
    start=time.perf_counter();B=scaler.transform(imp.transform(T));prob=model.predict_proba(B)
    predict_seconds=time.perf_counter()-start
    aligned=np.zeros((len(T),len(np.unique(y))));aligned[:,model.classes_.astype(int)]=prob
    assert np.isfinite(aligned).all() and np.allclose(aligned.sum(1),1,rtol=0,atol=1e-12)
    return aligned,dict(fit_seconds=fit_seconds,predict_seconds=predict_seconds,
        training_input_features=X.shape[1],DR_retained_features=len(model.selected_features_),
        discretization_sha256=hashlib.sha256(np.ascontiguousarray(Z).tobytes()).hexdigest(),
        resumed_preprocessing_columns=discretizer.resumed_columns_,
        diagnostic_fit_time_scope='current invocation only; formal serial timing disables preprocessing checkpoints',
        discretization_backend=getattr(discretizer,'actual_backend_','sklearn_reference'),
        native_fallback_features=len(getattr(discretizer,'native_fallback_features_',[])),**model.structure())


def one_split(execution,meta,repeat,fold,hashes):
    assert source_hashes()==hashes,'AHDT implementation changed after experiment lock'
    target=ROOT/'executions'/execution;rr.ROOT=target
    path=target/'results/literature'/f"{meta['dataset']}__r{repeat}f{fold}__AHDT.json"
    if path.exists():
        row=json.loads(path.read_text());assert row['implementation_sha256']==hashes and row['data_sha256']==meta['sha256']
        return
    assert hashlib.sha256((target/'data'/meta['file']).read_bytes()).hexdigest()==meta['sha256']
    X,y,classes=rr.load_data(meta);splits=rr.splitfile(meta,X,y)
    s=next(s for s in splits if s['repeat']==repeat and s['fold']==fold)
    train,test=np.array(s['train']),np.array(s['test'])
    start=time.perf_counter();trials=[];caches=[{} for _ in s['inner']]
    checkpoint_root=ROOT/'private/ahdt_exact_state'/execution/meta['dataset']/f'r{repeat}f{fold}'
    for params in GRID:
        values=[]
        for index,inner in enumerate(s['inner']):
            a,b=np.array(inner['train']),np.array(inner['validation'])
            prob,_=fit_once(params,X[a],y[a],X[b],cache=caches[index],checkpoint_path=checkpoint_root/f'inner{index}.npz')
            score=rr.metrics(y[b],prob)['f1_macro']
            assert abs(score-probability_metrics(y[b],prob)['f1_macro'])<1e-12
            values.append(score)
        trials.append(dict(params=params,inner_scores=values,mean=float(np.mean(values))))
    tuning_seconds=time.perf_counter()-start
    best=trials[int(np.argmax([t['mean'] for t in trials]))]['params']
    prob,detail=fit_once(best,X[train],y[train],X[test],checkpoint_path=checkpoint_root/'outer.npz')
    again,repeat_detail=fit_once(best,X[train],y[train],X[test],checkpoint_path=checkpoint_root/'outer_duplicate.npz')
    error=float(abs(prob-again).max())
    assert error==0. and repeat_detail['discretization_sha256']==detail['discretization_sha256']
    native=ROOT/'private/optional_native_reference'/execution/path.name
    native_error=None
    if native.exists():
        reference=json.loads(native.read_text())
        assert reference['test_indices']==test.tolist() and reference['classes']==classes.tolist()
        assert reference['y_true']==y[test].tolist() and reference['params']==best and reference['tuning']==trials
        assert reference['discretization_sha256']==detail['discretization_sha256']
        for field in ['nodes','leaves','max_depth']:assert reference[field]==detail[field]
        native_error=float(abs(prob-np.asarray(reference['probabilities'])).max())
        assert native_error==0.,'Equivalent backend changed the preserved native prediction'
    metrics={**rr.metrics(y[test],prob),**probability_metrics(y[test],prob)}
    rr.dump(path,dict(dataset=meta['dataset'],model='AHDT',execution=execution,repeat=repeat,fold=fold,
        seed=s['seed']+fold,test_indices=test.tolist(),y_true=y[test].tolist(),classes=classes.tolist(),
        probabilities=prob.tolist(),params=best,tuning=trials,tuning_seconds=tuning_seconds,metrics=metrics,
        repeat_probability_errors=[error],data_sha256=meta['sha256'],implementation_sha256=hashes,
        preserved_native_probability_error=native_error,
        implementation='AHDT paper reproduction: multiway WDR splits, used features removed per path; DR 30th-percentile filter',
        reproduction_conventions='printed absolute silhouette; k=2..10 with five K-means++ starts; singleton nearest-centroid merges and refinements; nearest-centroid out-of-sample bins; native depth/split grid',
        paper_linked_code_scope='DR, neighbor contrast and adaptive alpha verified against linked source; paper/code discrepancies explicitly retained in method description',
        execution_type='fresh inner-CV selection and independently refitted duplicate outer pipelines',**detail))
    # Committed raw predictions supersede this split's temporary training state.
    for name in ['inner0','inner1','inner2','outer','outer_duplicate']:
        (checkpoint_root/(name+'.npz')).unlink(missing_ok=True)
    print('NEW_AHDT_FIT',execution,meta['dataset'],repeat,fold,'all_features',X.shape[1],
          'accuracy',round(metrics['accuracy'],5),'macro_F1',round(metrics['f1_macro'],5),flush=True)


def main(jobs):
    if jobs<1 or not __debug__:raise ValueError('Positive jobs and assertions required')
    require_algorithms(['AHDT']);inventory=json.loads((ROOT/'results/data_inventory.json').read_text())
    hashes=source_hashes();lock=ROOT/'private/ahdt_implementation_lock.json'
    if lock.exists():assert json.loads(lock.read_text())==hashes
    else:rr.dump(lock,hashes)
    status=ROOT/'private/ahdt_execution_status.json'
    for execution in EXECUTIONS:
        rr.dump(status,dict(status='RUNNING',execution=execution,implementation_sha256=hashes,
                            expected_outer_records_per_execution=225,complete_requested_algorithm_executions=0))
        print('AHDT_ALL_FEATURE_EXPERIMENT_START',execution,'all 15 datasets; four configurations',flush=True)
        tasks=[(m,r,f) for m in inventory for r in range(3) for f in range(5)]
        while tasks:
            workers=available_workers(jobs);batch=tasks[:2*workers]
            print('AHDT_INDEPENDENT_OUTER_WORKERS',workers,'remaining',len(tasks),flush=True)
            Parallel(n_jobs=workers)(delayed(one_split)(execution,m,r,f,hashes) for m,r,f in batch)
            tasks=tasks[len(batch):]
        assert len(list((ROOT/'executions'/execution/'results/literature').glob('*__AHDT.json')))==225
    rr.dump(status,dict(status='COMPLETED',executions=len(EXECUTIONS),records_per_execution=225,
                         complete_requested_algorithm_executions=0))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--jobs',type=int,default=1)
    main(parser.parse_args().jobs)
