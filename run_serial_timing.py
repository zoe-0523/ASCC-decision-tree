"""Three serial timing passes on the preselected R01 repeat-zero/fold-zero.

Run only after all parallel scientific work has exited. Every timed fit starts
from the full raw training features, with no tuning or preprocessing cache.
The native libraries/JVM/JIT are warmed equally before measurements. Partial
timing sessions are archived and restarted rather than mixed across sessions.
"""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib,json,os,platform,shutil,time,uuid
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from study_contract import ALGORITHMS,EXECUTIONS
from run_robustness_experiment import refit_and_predict,rr,ni,main_path
from audit_execution import independently_score
from render_ablation_and_time import validate_timing

ROOT=Path(__file__).resolve().parents[1]


def require_exclusive_science(root):
    state=json.loads((root/'private/run_live_state.json').read_text())
    if state['status']!='FINAL_AUDIT_AND_SERIAL_TIMING':
        raise ValueError('Serial timing requires the supervised scientific stages to be stopped')
    if state.get('accepted_executions')!=list(EXECUTIONS):
        raise ValueError('Serial timing scope differs from the final accepted executions')
    required={'shared','ccfdt','ascc_extras','ahdt','ewdt','j48_features','robustness'}
    records={r['name']:r for r in state['processes']}
    if ('fourth' in records or any(r['alive'] for r in records.values())
        or not required.issubset(records) or any(records[n]['returncode']!=0 for n in required)):
        raise ValueError('A required training stage is incomplete or still active')


def run():
    require_exclusive_science(ROOT)
    root=ROOT/'executions/R01';rr.ROOT=root;ni.ROOT=root
    inventory=json.loads((root/'results/data_inventory.json').read_text());datasets=[m['dataset'] for m in inventory]
    output=root/'results/serial_timing';status=ROOT/'private/serial_timing_status.json'
    final=root/'tables/serial_timing.csv'
    if status.exists() and json.loads(status.read_text()).get('status')=='COMPLETED':
        validate_timing(pd.read_csv(final),datasets);return
    if output.exists():
        archive=ROOT/'private/incomplete_timing_sessions'/uuid.uuid4().hex
        archive.parent.mkdir(exist_ok=True);shutil.move(output,archive)
    output.mkdir(parents=True)
    session=uuid.uuid4().hex;start=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
    # Warm all six adapters on the same small balanced raw training problem.
    rng=np.random.default_rng(20261124);warmX=rng.normal(size=(30,12));warmY=np.arange(30)%3
    defaults={'ASCC':dict(max_depth=3,min_samples_leaf=2),'ID3':dict(max_depth=3,min_samples_leaf=2),
              'C4.5':dict(confidence_factor=.25,min_samples_leaf=2),'EWDT':dict(max_depth=3,min_samples_leaf=2),
              'CCFDT':dict(max_depth=3,min_samples_leaf=2),'AHDT':dict(max_depth=5,min_samples_split=10)}
    records=[]
    with threadpool_limits(limits=1):
        for name in ALGORITHMS:refit_and_predict(name,defaults[name],warmX,warmY,warmX[:5],20261124)
        for trial in range(3):
            for number,meta in enumerate(inventory):
                require_exclusive_science(ROOT)
                data=root/'data'/meta['file']
                if hashlib.sha256(data.read_bytes()).hexdigest()!=meta['sha256']:raise ValueError('Timing data changed')
                X,y,classes=rr.load_data(meta)
                split=next(s for s in rr.splitfile(meta,X,y) if s['repeat']==0 and s['fold']==0)
                tr,te=np.asarray(split['train']),np.asarray(split['test'])
                # Rotate both by trial and dataset to distribute order effects.
                shift=(trial+number)%len(ALGORITHMS);order=ALGORITHMS[shift:]+ALGORITHMS[:shift]
                for order_index,name in enumerate(order):
                    source=main_path(root,meta['dataset'],0,name);selected=json.loads(source.read_text())
                    if selected['classes']!=classes.tolist() or selected['test_indices']!=te.tolist():
                        raise ValueError('Wrong timing reference split or class convention')
                    wall=time.perf_counter()
                    probability,details=refit_and_predict(name,selected['params'],X[tr],y[tr],X[te],split['seed'])
                    wall=time.perf_counter()-wall
                    error=float(np.max(abs(probability-np.asarray(selected['probabilities']))))
                    if error>1e-12:raise ValueError('Timed refit differs from selected main model')
                    for key in ['nodes','leaves','max_depth']:
                        if details[key]!=selected[key]:raise ValueError('Timed tree structure differs')
                    scored=independently_score(y[te],probability)
                    for key,value in scored.items():
                        if abs(value-selected['metrics'][key])>1e-12:raise ValueError('Timed refit metric differs')
                    row=dict(dataset=meta['dataset'],model=name,trial=trial,execution='R01',
                        timing_design='serial_selected_pipeline_no_tuning',timing_session=session,
                        session_start=start,order_within_dataset=order_index,n_train=len(tr),n_test=len(te),
                        input_features=X.shape[1],fit_seconds=details['fit_seconds'],predict_seconds=details['predict_seconds'],
                        invocation_wall_seconds=wall,probability_maximum_error=error,
                        main_record_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                        data_sha256=meta['sha256'],params=selected['params'],**{k:details[k] for k in ['nodes','leaves','max_depth']})
                    rr.dump(output/f"{meta['dataset']}__{name}__t{trial}.json",row);records.append(row)
                    rr.dump(status,dict(status='RUNNING',completed=len(records),expected=270,timing_session=session))
                    print('SERIAL_TIMING',trial,meta['dataset'],name,'fit',row['fit_seconds'],'predict',row['predict_seconds'],flush=True)
    frame=pd.DataFrame(records);validate_timing(frame,datasets)
    if frame.timing_session.nunique()!=1:raise ValueError('Mixed timing sessions')
    frame.to_csv(final,index=False)
    rr.dump(status,dict(status='COMPLETED',completed=270,timing_session=session,started=start,
        finished=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),python=platform.python_version(),
        precision='monotonic perf_counter; seconds; no tuning; no preprocessing checkpoints; one library thread',
        statistical_scope='three timing trials on one fixed selected split, not three independent datasets'))


if __name__=='__main__':run()
