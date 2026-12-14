"""Retained descriptive experiments, recomputed for the six-tree study."""
from pathlib import Path
import hashlib,itertools,json
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler
from audit_robustness import audit as audit_robustness
from study_contract import ALGORITHMS,METRICS


def build(root):
    root=Path(root);output=root/'tables';inventory=json.loads((root/'results/data_inventory.json').read_text())
    audit_robustness(root,complete=True)
    robustness=[];selection=[];pair_rows=[];structure=[];examples=[]
    methods=[*ALGORITHMS,'node_local','fixed_conductance']
    for meta in inventory:
        dataset=meta['dataset'];raw=pd.read_csv(root/'data'/meta['file'],header=None)
        X=raw.iloc[:,:-1].to_numpy(float);classes,y=np.unique(raw.iloc[:,-1].astype(str),return_inverse=True)
        counts=np.bincount(y);Z=StandardScaler().fit_transform(X)
        distance=cdist(Z,Z,metric='sqeuclidean');np.fill_diagonal(distance,np.inf)
        neighbors=np.argsort(distance,axis=1,kind='stable')[:,:5]
        structure.append(dict(dataset=dataset,samples=len(y),features=X.shape[1],classes=len(classes),
            gini_mixing=float(1-np.sum((counts/len(y))**2)),paper_overlap=float(1-counts.max()/len(y)),
            five_neighbor_label_mismatch=float(np.mean(y[neighbors]!=y[:,None])),dimension_to_sample=X.shape[1]/len(y),
            scope='full-data descriptive analysis only; never used for model training or selection'))
        for sample in range(min(5,len(y))):
            examples.append(dict(dataset=dataset,sample_index_1based=sample+1,class_label=classes[y[sample]],
                                 **{f'feature_{j+1}':X[sample,j] for j in range(min(8,X.shape[1]))}))
        for model in methods:
            folder=('main' if model in {'ASCC','ID3','C4.5'} else 'literature' if model in ALGORITHMS else 'ablation')
            records=[]
            for repeat in range(3):
                for fold in range(5):
                    path=root/'results'/folder/f'{dataset}__r{repeat}f{fold}__{model}.json'
                    record=json.loads(path.read_text())
                    features=record['selected_features']
                    if model=='C4.5':
                        metadata=json.loads((root/'results/j48_features'/path.name).read_text())
                        if metadata['main_record_sha256']!=hashlib.sha256(path.read_bytes()).hexdigest():
                            raise ValueError('Stale J48 selected-feature metadata')
                        if metadata['max_probability_error']>1e-12:raise ValueError('J48 metadata refit mismatch')
                        features=metadata['actual_split_features']
                    if len(set(features))!=len(features) or any(j<0 or j>=X.shape[1] for j in features):
                        raise ValueError('Invalid split-feature indices')
                    selection.append(dict(dataset=dataset,model=model,repeat=repeat,fold=fold,
                        actual_split_feature_count=len(features),selected_features=json.dumps(features)))
                    # A pruned root leaf has no surviving learned conductance;
                    # its all-one fallback and the fixed-conductance ablation
                    # must not create an apparently perfect learned ranking.
                    conductance=(set(record.get('top_conductance_features',[]))
                                 if model in {'ASCC','node_local'} and record['nodes']>1 else None)
                    records.append((repeat,fold,set(features),conductance))
            for (ra,fa,A,CA),(rb,fb,B,CB) in itertools.combinations(records,2):
                union=A|B
                comparable=CA is not None and CB is not None and bool(CA|CB)
                pair_rows.append(dict(dataset=dataset,model=model,repeat_a=ra,fold_a=fa,repeat_b=rb,fold_b=fb,
                    intersection=len(A&B),union=len(union),jaccard=len(A&B)/len(union) if union else np.nan,
                    empty_both=not union,top_conductance_comparable=comparable,
                    top_conductance_intersection=len(CA&CB) if comparable else np.nan,
                    top_conductance_union=len(CA|CB) if comparable else np.nan,
                    top_conductance_jaccard=len(CA&CB)/len(CA|CB) if comparable else np.nan))
        for path in (root/'results/robustness').glob(dataset+'__*.json'):
            record=json.loads(path.read_text())
            for point in record['values']:
                robustness.append(dict(dataset=dataset,model=record['model'],repeat=record['repeat'],
                    kind=point['kind'],level=point['level'],**{k:point[k] for k in METRICS}))
    robustness=pd.DataFrame(robustness).sort_values(['dataset','model','repeat','kind','level'],kind='stable').reset_index(drop=True)
    if len(robustness)!=2160 or robustness.duplicated(['dataset','model','repeat','kind','level']).any():
        raise ValueError('Incomplete robustness numerical cohort')
    robustness.to_csv(output/'robustness.csv',index=False)
    pairs=pd.DataFrame(pair_rows);pairs.to_csv(output/'feature_stability_pairs.csv',index=False,na_rep='N/A')
    aggregate=pairs.groupby(['dataset','model']).agg(
        jaccard_mean=('jaccard','mean'),comparable_pairs=('jaccard','count'),empty_both_pairs=('empty_both','sum'),
        top_conductance_jaccard_mean=('top_conductance_jaccard','mean'),
        top_conductance_comparable_pairs=('top_conductance_jaccard','count')).reset_index()
    # Empty/empty sets have no split-stability score; the explicit pair count
    # records that fact. Never replace undefined stability by perfect stability.
    aggregate.to_csv(output/'feature_stability_summary.csv',index=False,na_rep='N/A')
    pd.DataFrame(selection).to_csv(output/'selected_split_features.csv',index=False)
    pd.DataFrame(structure).to_csv(output/'data_structure_descriptive.csv',index=False)
    pd.DataFrame(examples).to_csv(output/'input_data_examples.csv',index=False)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path);build(parser.parse_args().root)
