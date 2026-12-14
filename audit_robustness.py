"""Independent audit of held-out corruption predictions; internal checks only."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
import pandas as pd
from audit_execution import independently_score
from study_contract import ALGORITHMS,METRICS,EXECUTIONS

EXPECTED={('missing',v) for v in [0.,.05,.1,.3]}|{('gaussian_noise',v) for v in [0.,.1,.3,.5]}


def audit(root,complete=False):
    root=Path(root)
    if root.name not in EXECUTIONS:raise ValueError('Unknown software execution')
    inventory=json.loads((root/'results/data_inventory.json').read_text())
    by_name={m['dataset']:m for m in inventory};keys=set();maximum=0.;points=0
    data_cache={}
    for path in (root/'results/robustness').glob('*.json'):
        row=json.loads(path.read_text());dataset=row['dataset'];model=row['model'];repeat=row['repeat']
        if dataset not in by_name or model not in ALGORITHMS or repeat not in range(3):raise ValueError('Unexpected robustness case')
        key=dataset,model,repeat
        if key in keys:raise ValueError('Duplicate robustness case')
        keys.add(key);meta=by_name[dataset]
        if row['data_sha256']!=meta['sha256'] or row['execution']!=root.name or row['fold']!=0:
            raise ValueError('Robustness provenance mismatch')
        source=root/'results'/('main' if model in {'ASCC','ID3','C4.5'} else 'literature')/f'{dataset}__r{repeat}f0__{model}.json'
        main=json.loads(source.read_text())
        if row['main_record_sha256']!=hashlib.sha256(source.read_bytes()).hexdigest() or row['params']!=main['params']:
            raise ValueError('Wrong fixed main model for robustness')
        for field in ['test_indices','y_true','classes']:
            if row[field]!=main[field]:raise ValueError('Robustness labels or probability columns differ from main predictions')
        split=next(s for s in json.loads((root/'results/splits'/(dataset+'.json')).read_text()) if s['repeat']==repeat and s['fold']==0)
        if row['test_indices']!=split['test'] or row['corruption_seed']!=split['seed']+909:
            raise ValueError('Wrong held-out split or common corruption seed')
        if dataset not in data_cache:
            raw=root/'data'/meta['file']
            if hashlib.sha256(raw.read_bytes()).hexdigest()!=meta['sha256']:raise ValueError('Raw dataset changed')
            data=pd.read_csv(raw,header=None);data_cache[dataset]=data.iloc[:,:-1].to_numpy(dtype=float)
        X=data_cache[dataset][split['train']]
        sd=np.std(X,axis=0);sd[np.ptp(X,axis=0)==0]=0.
        if row['noise_scale_sha256']!=hashlib.sha256(np.ascontiguousarray(sd).tobytes()).hexdigest():
            raise ValueError('Noise scaling does not use the common outer training data')
        conditions=[(v['kind'],v['level']) for v in row['values']]
        if len(conditions)!=8 or set(conditions)!=EXPECTED:raise ValueError('Incomplete or duplicate corruption levels')
        if row['clean_probability_maximum_error']>1e-12:raise ValueError('Clean robustness fit differs from main prediction')
        for point in row['values']:
            p=np.asarray(point['probabilities']);score=independently_score(row['y_true'],p)
            for metric in METRICS:
                error=abs(score[metric]-point[metric]);maximum=max(maximum,error)
                if error>1e-12:raise ValueError('Corruption metric mismatch')
            if point['level']==0. and not np.allclose(p,main['probabilities'],rtol=0,atol=1e-12):
                raise ValueError('Zero-level corruption differs from the main prediction')
            points+=1
    expected={(m['dataset'],a,r) for m in inventory for a in ALGORITHMS for r in range(3)}
    if complete and keys!=expected:raise ValueError('Six-model robustness cases are incomplete')
    return dict(status='PASS',execution=root.name,cases_checked=len(keys),prediction_points_checked=points,
                six_metric_maximum_error=maximum,complete_requested_model_robustness=keys==expected)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path);parser.add_argument('--complete',action='store_true')
    options=parser.parse_args();print(json.dumps(audit(options.root,options.complete)),flush=True)
