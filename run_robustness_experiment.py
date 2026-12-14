"""Fresh fixed-model corruption experiments on outer test fold zero.

Retains the preceding study's design: three CV repetitions, fold zero only,
common raw test corruptions scaled by outer-training population SD. These
results are not full OOF performance. No test outcome retunes the model.
"""
from pathlib import Path
import argparse,hashlib,json,os,sys,time
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
import numpy as np
from study_contract import ALGORITHMS,EXECUTIONS,require_algorithms
from six_metrics import probability_metrics
from audit_execution import independently_score

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'source'))
import run_research as rr
import nominal_id3 as ni

LEVELS={'missing':(0.,.05,.10,.30),'gaussian_noise':(0.,.1,.3,.5)}


def corruptions(Xtrain,Xtest,seed):
    Xtrain=np.asarray(Xtrain,dtype=float);Xtest=np.asarray(Xtest,dtype=float)
    if not np.isfinite(Xtrain).all() or not np.isfinite(Xtest).all():
        raise ValueError('This locked full-data corruption protocol requires finite raw input')
    sd=np.std(Xtrain,axis=0);sd[np.ptp(Xtrain,axis=0)==0]=0.
    values=[]
    for kind,levels in LEVELS.items():
        for level in levels:
            rng=np.random.default_rng(seed+909);features=Xtest.copy()
            if kind=='missing':features[rng.random(features.shape)<level]=np.nan
            else:features+=rng.standard_normal(features.shape)*sd*level
            values.append((kind,level,features))
    return values,sd


def main_path(root,dataset,repeat,model):
    folder='main' if model in {'ASCC','ID3','C4.5'} else 'literature'
    return root/'results'/folder/f'{dataset}__r{repeat}f0__{model}.json'


def refit_and_predict(name,params,X,y,T,seed):
    if name=='ASCC':return rr.fit_once('ASCC',params,X,y,T,seed)
    if name=='C4.5':return rr.fit_once('C4.5-J48',params,X,y,T,seed)
    if name=='ID3':return ni.fit_once(params,X,y,T)
    if name=='EWDT':
        from run_ewdt_experiment import fit_once
        return fit_once(params,X,y,T)
    if name=='CCFDT':
        from run_ccfdt_experiment import fit_once
        return fit_once(params,X,y,T)
    if name=='AHDT':
        from run_ahdt_experiment import fit_once
        return fit_once(params,X,y,T,checkpoint_path=None)
    raise NotImplementedError(name+' method definition is not yet verified; no substitute classifier is permitted')


def one_case(execution,meta,repeat,model):
    require_algorithms([model]);root=ROOT/'executions'/execution;rr.ROOT=root;ni.ROOT=root
    source=main_path(root,meta['dataset'],repeat,model);main=json.loads(source.read_text())
    source_sha=hashlib.sha256(source.read_bytes()).hexdigest()
    target=root/'results/robustness'/f"{meta['dataset']}__r{repeat}__{model}.json"
    if target.exists():
        row=json.loads(target.read_text())
        if row['main_record_sha256']!=source_sha or row['data_sha256']!=meta['sha256']:
            raise ValueError('Robustness result no longer corresponds to its selected main model')
        return
    if hashlib.sha256((root/'data'/meta['file']).read_bytes()).hexdigest()!=meta['sha256']:
        raise ValueError('Raw dataset bytes changed')
    X,y,classes=rr.load_data(meta)
    split=next(s for s in rr.splitfile(meta,X,y) if s['repeat']==repeat and s['fold']==0)
    tr,te=np.asarray(split['train']),np.asarray(split['test']);seed=split['seed']
    if (main['test_indices']!=te.tolist() or main['classes']!=classes.tolist()
        or main['execution']!=execution or main['model']!=model or main['params'] is None):
        raise ValueError('Wrong selected-model provenance')
    experiments,sd=corruptions(X[tr],X[te],seed)
    # Predict one stacked matrix after a single fresh training fit, so every
    # corruption level shares exactly the same fitted model and preprocessing.
    tests=np.concatenate([X[te],*[r[2] for r in experiments]],axis=0)
    probability,details=refit_and_predict(model,main['params'],X[tr],y[tr],tests,seed)
    clean=probability[:len(te)];reference=np.asarray(main['probabilities'])
    clean_error=float(np.max(abs(clean-reference)))
    if clean_error>1e-12:raise ValueError('Fresh robustness fit differs from the main clean prediction')
    values=[]
    for index,(kind,level,features) in enumerate(experiments,1):
        p=probability[index*len(te):(index+1)*len(te)]
        scores=probability_metrics(y[te],p);independent=independently_score(y[te],p)
        if any(abs(scores[k]-independent[k])>1e-12 for k in scores):raise ValueError('Corruption metric mismatch')
        if level==0. and not np.allclose(p,reference,rtol=0,atol=1e-12):
            raise ValueError('Zero corruption does not recover main held-out probabilities')
        values.append(dict(kind=kind,level=level,probabilities=p.tolist(),**scores))
    rr.dump(target,dict(dataset=meta['dataset'],execution=execution,model=model,repeat=repeat,fold=0,
        params=main['params'],test_indices=te.tolist(),y_true=y[te].tolist(),classes=classes.tolist(),
        data_sha256=meta['sha256'],main_record_sha256=source_sha,
        main_implementation_sha256=main.get('implementation_sha256','unchanged original delivered implementation'),
        clean_probability_maximum_error=clean_error,corruption_seed=seed+909,
        noise_scale_sha256=hashlib.sha256(np.ascontiguousarray(sd).tobytes()).hexdigest(),
        design='outer test fold zero only; three CV repetitions; model fixed across levels; population SD from common outer training data',
        fit_seconds_diagnostic=details['fit_seconds'],values=values))
    print('FRESH_ROBUSTNESS',execution,meta['dataset'],repeat,model,'clean max difference',clean_error,flush=True)


def main(models):
    require_algorithms(models)
    inventory=json.loads((ROOT/'results/data_inventory.json').read_text())
    pending=[(e,m,r,a) for e in EXECUTIONS for m in inventory for r in range(3) for a in models]
    completed=set();expected=len(pending)
    while pending:
        ready=[task for task in pending if main_path(ROOT/'executions'/task[0],task[1]['dataset'],task[2],task[3]).exists()]
        rr.dump(ROOT/'private/robustness_execution_status.json',dict(status='RUNNING' if ready else 'WAITING_FOR_MAIN_MODEL',
            completed_cases=len(completed),expected_cases=expected,requested_models=list(models),
            complete_requested_algorithm_executions=0))
        if not ready:time.sleep(10);continue
        for execution,meta,repeat,model in ready:
            one_case(execution,meta,repeat,model);completed.add((execution,meta['dataset'],repeat,model))
            rr.dump(ROOT/'private/robustness_execution_status.json',dict(status='RUNNING',
                completed_cases=len(completed),expected_cases=expected,requested_models=list(models),
                last_completed=dict(execution=execution,dataset=meta['dataset'],repeat=repeat,model=model),
                complete_requested_algorithm_executions=0))
        pending=[t for t in pending if (t[0],t[1]['dataset'],t[2],t[3]) not in completed]
    rr.dump(ROOT/'private/robustness_execution_status.json',dict(status='COMPLETED',completed_cases=expected,
        requested_models=list(models),complete_requested_algorithm_executions=0))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--models',nargs='+',default=ALGORITHMS)
    main(tuple(parser.parse_args().models))
