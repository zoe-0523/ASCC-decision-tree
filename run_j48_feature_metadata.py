"""Independent selected-J48 refits for actual split-feature metadata.

Retains the preceding study's feature-stability analysis. An uncaptured
feature list in the main record is not treated as a tree using zero features.
These metadata refits are not new independent statistical repetitions.
"""
from pathlib import Path
import hashlib,json,os,re,sys,time,traceback
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from run_shared_baselines import rr,ROOT
from study_contract import EXECUTIONS
from research_models import WekaC45


def main():
    inventory=json.loads((ROOT/'results/data_inventory.json').read_text())
    status=ROOT/'private/j48_feature_metadata_execution_status.json'
    completed=set();expected=225*len(EXECUTIONS)
    try:
        while len(completed)<expected:
            ready=False
            for execution in EXECUTIONS:
                root=ROOT/'executions'/execution;rr.ROOT=root
                for meta in inventory:
                    sources=[]
                    for r in range(3):
                        for f in range(5):
                            key=(execution,meta['dataset'],r,f)
                            if key in completed:continue
                            source=root/'results/main'/f"{meta['dataset']}__r{r}f{f}__C4.5.json"
                            if not source.exists():continue
                            target=root/'results/j48_features'/source.name
                            digest=hashlib.sha256(source.read_bytes()).hexdigest()
                            if target.exists():
                                row=json.loads(target.read_text())
                                assert row['main_record_sha256']==digest and row['data_sha256']==meta['sha256']
                                completed.add(key);continue
                            sources.append((key,source,target,digest))
                    if not sources:continue
                    ready=True
                    assert hashlib.sha256((root/'data'/meta['file']).read_bytes()).hexdigest()==meta['sha256']
                    X,y,classes=rr.load_data(meta)
                    splits={(s['repeat'],s['fold']):s for s in rr.splitfile(meta,X,y)}
                    for key,source,target,digest in sources:
                        row=json.loads(source.read_text());s=splits[key[-2:]]
                        tr,te=np.asarray(s['train']),np.asarray(s['test'])
                        assert row['test_indices']==te.tolist() and row['classes']==classes.tolist()
                        imputer=SimpleImputer(strategy='median',keep_empty_features=True);scaler=StandardScaler()
                        A=scaler.fit_transform(imputer.fit_transform(X[tr]));T=scaler.transform(imputer.transform(X[te]))
                        model=WekaC45(**row['params']).fit(A,y[tr]);prob=model.predict_proba(T)
                        error=float(np.max(abs(prob-np.asarray(row['probabilities']))));assert error<1e-12
                        text=str(model.model_)
                        features=sorted({int(v) for v in re.findall(r'(?:^|\n)[\s|]*f(\d+)\s*(?:<=|>|=)',text)})
                        structure=model.structure()
                        for field in ['nodes','leaves','max_depth']:assert structure[field]==row[field]
                        assert all(0<=feature<meta['p'] for feature in features)
                        assert (not features)==(structure['nodes']==1)
                        rr.dump(target,dict(dataset=meta['dataset'],execution=execution,repeat=key[-2],fold=key[-1],
                            model='C4.5',params=row['params'],data_sha256=meta['sha256'],main_record_sha256=digest,
                            actual_split_features=features,actual_split_feature_count=len(features),
                            max_probability_error=error,tree_text=text,scope='metadata-only independent selected-model refit',**structure))
                        completed.add(key)
                        rr.dump(status,dict(status='RUNNING',completed_records=len(completed),expected_records=expected,
                            last_completed=list(key),independent_statistical_repetitions_added=0))
                        print('J48_ACTUAL_SPLIT_FEATURES',*key,'count',len(features),'prediction error',error,flush=True)
            if not ready:time.sleep(10)
        rr.dump(status,dict(status='COMPLETED',completed_records=expected,independent_statistical_repetitions_added=0))
    except BaseException:
        rr.dump(status,dict(status='FAILED',completed_records=len(completed),error=traceback.format_exc()));raise


if __name__=='__main__':main()
