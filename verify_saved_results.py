"""Portable read-only verification of the four stored original executions.

Added after fitting: this utility neither trains models nor alters predictions.
The original audit modules and fitted-source hashes remain unchanged. Temporary
audit views expose the one shared data directory to the original auditors.
"""
from pathlib import Path
from collections import Counter, defaultdict
from statistics import fmean
import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import tempfile

for variable in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[variable]='1'

ROOT=Path(__file__).resolve().parents[1]


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def scalar_score(truth, probabilities):
    k=len(probabilities[0]);prediction=[]
    for row in probabilities:
        assert len(row)==k and all(math.isfinite(v) and 0<=v<=1 for v in row)
        assert abs(math.fsum(row)-1)<=1e-12
        prediction.append(max(range(k),key=row.__getitem__))
    assert len(prediction)==len(truth)>0
    rates=[];supports=[]
    divide=lambda a,b:a/b if b else 0.
    for c in range(k):
        tp=sum(t==c and p==c for t,p in zip(truth,prediction))
        fp=sum(t!=c and p==c for t,p in zip(truth,prediction))
        fn=sum(t==c and p!=c for t,p in zip(truth,prediction));tn=len(truth)-tp-fp-fn
        assert tp+tn+fp+fn==len(truth)
        rates.append((divide(tp,tp+fp),divide(tp,tp+fn),divide(2*tp,2*tp+fp+fn),divide(tn,tn+fp)))
        supports.append(tp+fn)
    recall=fmean(r[1] for r in rates)
    values=dict(accuracy=fmean(t==p for t,p in zip(truth,prediction)),
        precision_macro=fmean(r[0] for r in rates),recall_macro=recall,
        f1_macro=fmean(r[2] for r in rates),specificity_macro=fmean(r[3] for r in rates),sensitivity_macro=recall)
    for name,index in [('precision_weighted',0),('recall_weighted',1),('f1_weighted',2)]:
        values[name]=math.fsum(r[index]*n for r,n in zip(rates,supports))/len(truth)
    return values


def link_or_copy(source,destination):
    destination.parent.mkdir(parents=True,exist_ok=True)
    try:os.link(source,destination)
    except OSError:shutil.copy2(source,destination)


def main():
    if not __debug__:
        raise RuntimeError('Run without -O so all verification checks remain enabled')
    from study_contract import ALGORITHMS,EXECUTIONS,METRICS
    from audit_execution import audit
    from audit_robustness import audit as robust_audit
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execution',action='append',choices=EXECUTIONS)
    args=parser.parse_args();executions=args.execution or list(EXECUTIONS)
    assert len(executions)==len(set(executions))
    assert tuple(EXECUTIONS)==('R01','R02','R03','R04') and len(ALGORITHMS)==6
    cohort=json.loads((ROOT/'results/software_execution_cohort.json').read_text())
    for name,expected in cohort['source_files_sha256'].items():
        assert digest(ROOT/'source'/name)==expected,('Original fitted/reviewed source changed',name)
    inventory={m['dataset']:m for m in json.loads((ROOT/'results/data_inventory.json').read_text())};assert len(inventory)==15
    for meta in inventory.values():assert digest(ROOT/'data'/meta['file'])==meta['sha256']
    with (ROOT/'tables/main_oof_repeat_results.csv').open(encoding='utf-8-sig') as f:
        canonical={(r['dataset'],r['model'],int(r['repeat'])):r for r in csv.DictReader(f)}
    assert len(canonical)==270
    results={};main_reference={};maximum=maximum_oof=maximum_probability=0.
    scalar_checks=main_records=oof_groups=provenance_records=0
    timing_sessions={}
    for execution in executions:
        original=ROOT/'executions'/execution
        provenance=json.loads((original/'results/software_execution_provenance.json').read_text())
        assert provenance['global_execution']==execution and provenance['statistical_repeats']==3
        assert provenance['seeds']==[20261124,20261125,20261126]
        assert len(provenance['records'])==provenance['record_files']
        for row in provenance['records']:
            relative=Path(row['file']);assert not relative.is_absolute() and '..' not in relative.parts
            assert digest(original/'results'/relative)==row['delivered_record_sha256']
            provenance_records+=1
        with tempfile.TemporaryDirectory(prefix='ascc_saved_results_') as temporary:
            view=Path(temporary)/execution
            for meta in inventory.values():link_or_copy(ROOT/'data'/meta['file'],view/'data'/meta['file'])
            for source in (original/'results').rglob('*.json'):
                link_or_copy(source,view/'results'/source.relative_to(original/'results'))
            scientific,_=audit(view,require_complete=True)
            robust=robust_audit(view,complete=True)
        groups=defaultdict(list);counts=Counter();lookup={}
        for folder in ('main','literature'):
            for path in sorted((original/'results'/folder).glob('*.json')):
                row=json.loads(path.read_text());assert row['execution']==execution and row['model'] in ALGORITHMS
                assert len(row['tuning'])==4 and all(len(t['inner_scores'])==3 for t in row['tuning'])
                for t in row['tuning']:assert abs(fmean(t['inner_scores'])-t['mean'])<=1e-12
                assert row['params']==row['tuning'][max(range(4),key=lambda k:row['tuning'][k]['mean'])]['params']
                scores=scalar_score(row['y_true'],row['probabilities']);assert set(METRICS)<=set(row['metrics'])
                for name,value in scores.items():
                    if name in row['metrics']:
                        maximum=max(maximum,abs(value-row['metrics'][name]));scalar_checks+=1
                key=(row['dataset'],row['model'],row['repeat'],row['fold']);assert key not in lookup
                lookup[key]=path
                if key not in main_reference:main_reference[key]=row
                else:
                    reference=main_reference[key]
                    for name in ('test_indices','y_true','classes','params'):assert row[name]==reference[name]
                    for left,right in zip(row['probabilities'],reference['probabilities']):
                        maximum_probability=max(maximum_probability,*(abs(a-b) for a,b in zip(left,right)))
                groups[key[:3]].append(row);counts[row['model']]+=1;main_records+=1
        assert dict(counts)==dict.fromkeys(ALGORITHMS,225)
        for key,folds in groups.items():
            assert sorted(r['fold'] for r in folds)==list(range(5))
            joined=sorted((idx,t,p) for r in folds for idx,t,p in zip(r['test_indices'],r['y_true'],r['probabilities']))
            assert [r[0] for r in joined]==list(range(inventory[key[0]]['n']))
            for metric,value in scalar_score([r[1] for r in joined],[r[2] for r in joined]).items():
                maximum_oof=max(maximum_oof,abs(value-float(canonical[key][metric])))
            oof_groups+=1
        j48=list((original/'results/j48_features').glob('*.json'));assert len(j48)==225
        for path in j48:
            row=json.loads(path.read_text());main=lookup[(row['dataset'],'C4.5',row['repeat'],row['fold'])]
            assert row['execution']==execution and row['main_record_sha256']==digest(main)
            assert row['max_probability_error']<=1e-12
            assert row['actual_split_feature_count']==len(row['actual_split_features'])
        timings=list((original/'results/serial_timing').glob('*.json'))
        if timings:
            assert len(timings)==270
            timed=[json.loads(path.read_text()) for path in timings]
            assert len({r['timing_session'] for r in timed})==1
            assert {(r['dataset'],r['model'],r['trial']) for r in timed}=={(d,m,t) for d in inventory for m in ALGORITHMS for t in range(3)}
            for row in timed:
                assert row['execution']==execution and row['main_record_sha256']==digest(lookup[(row['dataset'],row['model'],0,0)])
                assert row['probability_maximum_error']<=1e-12 and row['fit_seconds']>0 and row['predict_seconds']>=0
            timing_sessions[execution]=dict(records=270,session=timed[0]['timing_session'])
        results[execution]=dict(classification_counts=dict(counts),scientific_audit=scientific,
            robustness_audit=robust,j48_metadata_records=len(j48),origin=provenance['origin'])
    assert max(maximum,maximum_oof,maximum_probability)<=1e-12
    print(json.dumps(dict(status='PASS',executions=results,classification_records=main_records,
        stored_main_metric_checks=scalar_checks,complete_five_fold_oof_groups=oof_groups,
        provenance_bound_records=provenance_records,maximum_scalar_metric_difference=maximum,
        maximum_oof_to_canonical_csv_difference=maximum_oof,maximum_cross_execution_probability_difference=maximum_probability,
        dedicated_timing_sessions=timing_sessions,statistical_repeats=3,models_fitted=0,
        software_executions_added=0,original_data_and_result_files_modified=False),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
