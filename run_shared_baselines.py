"""Fresh nested-CV fits for the three established single-tree implementations.

Outputs belong to the requested six-algorithm study, but do not constitute
an six-algorithm result until the other three algorithms are implemented,
audited and run on the same splits. Prior results are comparison evidence.
"""
from pathlib import Path
import argparse,hashlib,json,os,shutil,sys,time
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
import numpy as np
from joblib import Parallel,delayed

ROOT=Path(__file__).resolve().parents[1]
PREVIOUS=ROOT
sys.path.insert(0,str(PREVIOUS/'source'))
import run_research as rr
import nominal_id3 as ni
from six_metrics import probability_metrics
from study_contract import EXECUTIONS

MODELS=('ASCC','C4.5','ID3')


def setup():
    inventory=json.loads((PREVIOUS/'results/data_inventory.json').read_text())
    assert len(inventory)==15
    for item in inventory:
        assert hashlib.sha256((PREVIOUS/'data'/item['file']).read_bytes()).hexdigest()==item['sha256']
    for name in EXECUTIONS:
        target=ROOT/'executions'/name
        for folder in ['source','data','results/main','results/splits','results/oof','tables','logs','figures','reports']:
            (target/folder).mkdir(parents=True,exist_ok=True)
        for source in (PREVIOUS/'source').rglob('*'):
            if not source.is_file() or '__pycache__' in source.parts or source.suffix=='.pyc':continue
            relative=source.relative_to(PREVIOUS/'source')
            if 'results' in relative.parts:continue
            dest=target/'source'/relative;dest.parent.mkdir(parents=True,exist_ok=True)
            if dest.exists():assert dest.read_bytes()==source.read_bytes()
            else:shutil.copy2(source,dest)
        meta=target/'results/data_inventory.json'
        if meta.exists():assert json.loads(meta.read_text())==inventory
        else:rr.dump(meta,inventory)
        for item in inventory:
            source=PREVIOUS/'data'/item['file'];dest=target/'data'/item['file']
            if not dest.exists():
                try:os.link(source,dest)
                except OSError:shutil.copy2(source,dest)
            assert hashlib.sha256(dest.read_bytes()).hexdigest()==item['sha256']
    return inventory


def one_split(execution,meta,repeat,fold):
    root=ROOT/'executions'/execution
    rr.ROOT=root;ni.ROOT=root
    X,y,classes=rr.load_data(meta)
    splits=rr.splitfile(meta,X,y)
    s=next(v for v in splits if v['repeat']==repeat and v['fold']==fold)
    train,test=np.array(s['train']),np.array(s['test'])
    seed=s['seed']+fold
    for name in MODELS:
        path=root/'results/main'/f"{meta['dataset']}__r{repeat}f{fold}__{name}.json"
        if path.exists():
            saved=json.loads(path.read_text())
            assert saved['execution']==execution and saved['model']==name
            assert saved['test_indices']==test.tolist() and saved['y_true']==y[test].tolist()
            assert saved['data_sha256']==meta['sha256']
            continue
        legacy='C4.5-J48' if name=='C4.5' else 'ID3-cont' if name=='ID3' else 'ASCC'
        def fit(params,a,b):
            if name=='ID3':return ni.fit_once(params,X[a],y[a],X[b])
            return rr.fit_once(legacy,params,X[a],y[a],X[b],seed+900)
        start=time.perf_counter();trials=[]
        for params in rr.grid(legacy):
            scores=[]
            for inner in s['inner']:
                a,b=np.array(inner['train']),np.array(inner['validation'])
                probability,_=fit(params,a,b)
                original_score=rr.metrics(y[b],probability)['f1_macro']
                independent_score=probability_metrics(y[b],probability)['f1_macro']
                assert abs(original_score-independent_score)<1e-12
                scores.append(original_score)
            trials.append(dict(params=params,inner_scores=scores,mean=float(np.mean(scores))))
        tuning_seconds=time.perf_counter()-start
        best=trials[int(np.argmax([t['mean'] for t in trials]))]['params']
        if name=='ID3':probability,detail=ni.fit_once(best,X[train],y[train],X[test])
        else:probability,detail=rr.fit_once(legacy,best,X[train],y[train],X[test],seed)
        errors=[]
        for _ in range(2 if name=='ASCC' else 1):
            if name=='ID3':again,_=ni.fit_once(best,X[train],y[train],X[test])
            else:again,_=rr.fit_once(legacy,best,X[train],y[train],X[test],seed)
            error=float(np.max(np.abs(probability-again)))
            assert error<1e-12,(name,meta['dataset'],repeat,fold,error)
            errors.append(error)
        values=rr.metrics(y[test],probability)
        six=probability_metrics(y[test],probability)
        for key in ['accuracy','precision_macro','recall_macro','f1_macro']:assert abs(values[key]-six[key])<1e-12
        values.update(six)
        rr.dump(path,dict(dataset=meta['dataset'],model=name,execution=execution,
            repeat=repeat,fold=fold,seed=seed,test_indices=test.tolist(),y_true=y[test].tolist(),
            classes=classes.tolist(),probabilities=probability.tolist(),metrics=values,
            params=best,tuning=trials,tuning_seconds=tuning_seconds,
            repeat_probability_errors=errors,data_sha256=meta['sha256'],
            execution_type='fresh fits, including fresh inner-CV model selection; no prior predictions copied',**detail))
        print('NEW_FIT',execution,meta['dataset'],repeat,fold,name,
              'accuracy',round(six['accuracy'],5),'macro_F1',round(six['f1_macro'],5),flush=True)
    return meta['dataset'],repeat,fold


def main(jobs):
    if not __debug__ or jobs<1:raise ValueError('Assertions and positive jobs required')
    inventory=setup();status=ROOT/'private/shared_baselines_execution_status.json'
    for execution in EXECUTIONS:
        rr.dump(status,dict(status='RUNNING',execution=execution,models=list(MODELS),
            expected_records_per_execution=675,complete_requested_algorithm_experiment=False))
        tasks=[(meta,repeat,fold) for meta in inventory for repeat in range(3) for fold in range(5)]
        print('FRESH_SHARED_MODELS_START',execution,'225 splits; ASCC/C4.5/ID3; jobs',jobs,flush=True)
        Parallel(n_jobs=jobs)(delayed(one_split)(execution,meta,repeat,fold) for meta,repeat,fold in tasks)
        files=list((ROOT/'executions'/execution/'results/main').glob('*.json'))
        assert len(files)==675
        print('FRESH_SHARED_MODELS_COMPLETE',execution,'records',len(files),flush=True)
    rr.dump(status,dict(status='COMPLETED',executions=len(EXECUTIONS),models=list(MODELS),
        records_per_execution=675,complete_requested_algorithm_experiment=False))
    print('ACCEPTED_EXECUTIONS_OF_THE_THREE_SHARED_SINGLE_TREE_MODELS_COMPLETE',list(EXECUTIONS),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--jobs',type=int,default=4)
    args=parser.parse_args();main(args.jobs)
