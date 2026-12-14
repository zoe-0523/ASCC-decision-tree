"""Post-hoc descriptive evidence for RQ1-RQ4, without model fitting or tuning.

This does not turn an unavailable mechanism comparison into a passed hypothesis.
The confidence subset was fixed before this new calculation, after the original
study; it is not claimed to have been preregistered with the original fits.
"""
from pathlib import Path
from statistics import fmean,stdev
import itertools,json
import numpy as np
import pandas as pd
from audit_execution import audit,join_oof,independently_score
from study_contract import METRICS

PROTOCOL='POSTHOC_RQ_REVIEW_20261204_V1'
MARGIN=0.2
CONDITIONS=('ASCC','hard_route','no_pruning_same_growth','hard_route_no_pruning_same_growth')


def uncertain_mask(probability):
    p=np.asarray(probability,dtype=float)
    if (p.ndim!=2 or p.shape[1]<2 or not np.isfinite(p).all() or np.any(p<0)
        or not np.allclose(p.sum(axis=1),1,rtol=0,atol=1e-10)):
        raise ValueError('Invalid multiclass probabilities')
    ordered=np.sort(p,axis=1);margin=ordered[:,-1]-ordered[:,-2]
    return margin<=MARGIN,margin


def subset_scores(y,probability,mask):
    y=np.asarray(y);p=np.asarray(probability,dtype=float);mask=np.asarray(mask,dtype=bool)
    if mask.shape!=(len(y),) or len(p)!=len(y):raise ValueError('Subset shape mismatch')
    if not mask.any():return {key:np.nan for key in [*METRICS,'error','ece','brier']}
    y=y[mask];p=p[mask];scores=independently_score(y,p)
    confidence=p.max(axis=1);correct=p.argmax(axis=1)==y
    bins=np.minimum((confidence*10).astype(int),9)
    ece=0.
    for b in range(10):
        part=bins==b
        if part.any():ece+=float(part.mean())*abs(float(correct[part].mean())-float(confidence[part].mean()))
    scores.update(error=1-scores['accuracy'],ece=ece,
                  brier=float(np.mean(np.sum((p-np.eye(p.shape[1])[y])**2,axis=1))))
    return scores


def stability(a,b,universe):
    a=set(a);b=set(b)
    if universe<1 or any(i<0 or i>=universe for i in a|b):raise ValueError('Invalid common feature universe')
    union=a|b;jaccard=len(a&b)/len(union) if union else np.nan
    if not a or not b:return jaccard,np.nan,'empty feature set'
    if len(a)!=len(b):return jaccard,np.nan,'unequal subset sizes'
    k=len(a)
    if k>=universe:return jaccard,np.nan,'full feature universe; Kuncheva denominator is zero'
    return jaccard,(universe*len(a&b)-k*k)/(k*(universe-k)),''


def load_rows(root,dataset,repeat,condition):
    folder='main' if condition=='ASCC' else 'ablation' if condition=='hard_route' else 'pruning_control'
    return [json.loads((root/'results'/folder/f'{dataset}__r{repeat}f{fold}__{condition}.json').read_text()) for fold in range(5)]


def build(root):
    root=Path(root);audit(root,require_complete=True)
    inventory=json.loads((root/'results/data_inventory.json').read_text())
    masks=[];boundary=[];pairs=[];mechanisms=[]
    for meta in inventory:
        data=pd.read_csv(root/'data'/meta['file'],header=None,usecols=[meta['p']])
        classes,y=np.unique(data.iloc[:,0].astype(str),return_inverse=True)
        if len(classes)!=meta['classes']:raise ValueError('Declared classes differ')
        for repeat in range(3):
            reference,_=join_oof(load_rows(root,meta['dataset'],repeat,'ASCC'),y,len(classes))
            mask,margin=uncertain_mask(reference)
            masks.extend(dict(dataset=meta['dataset'],repeat=repeat,sample_index=i+1,
                              selected=bool(mask[i]),ascc_top_two_probability_margin=float(margin[i]),
                              fixed_margin=MARGIN,protocol=PROTOCOL) for i in range(len(y)))
            for condition in CONDITIONS:
                probability,_=join_oof(load_rows(root,meta['dataset'],repeat,condition),y,len(classes))
                boundary.append(dict(dataset=meta['dataset'],repeat=repeat,condition=condition,
                    subset_samples=int(mask.sum()),all_samples=len(y),declared_classes=len(classes),
                    present_classes=int(len(np.unique(y[mask]))),decision_rule='argmax',
                    reference_condition='ASCC',fixed_margin=MARGIN,protocol=PROTOCOL,
                    **subset_scores(y,probability,mask)))
            for condition in ['ASCC','node_local','fixed_conductance','no_energy']:
                folder='main' if condition=='ASCC' else 'ablation'
                rows=[json.loads((root/'results'/folder/f"{meta['dataset']}__r{repeat}f{fold}__{condition}.json").read_text()) for fold in range(5)]
                for row in rows:
                    info=row['audit'];entry=dict(dataset=meta['dataset'],repeat=repeat,fold=row['fold'],condition=condition)
                    for field in ['candidate_evaluations','soft_feature_evaluations','hard_threshold_evaluations',
                                  'soft_threshold_evaluations','threshold_evaluations','nodes_before_pruning',
                                  'internal_nodes','mean_energy','mean_balance_penalty','energy_balance_redundant']:
                        entry[field]=info.get(field,np.nan)
                    entry.update(nodes=row['nodes'],leaves=row['leaves'],max_depth=row['max_depth'])
                    entry['energy_balance_identity_residual']=(info['mean_energy']-(1+info['mean_balance_penalty'])/2
                        if info.get('energy_balance_redundant') and info.get('internal_nodes',0)>0 else np.nan)
                    mechanisms.append(entry)
                if condition=='no_energy':continue
                for a,b in itertools.combinations(rows,2):
                    for kind in ['actual_split_features','effective_conductance_features']:
                        reason=''
                        if kind=='actual_split_features':
                            ja,ku,reason=stability(a['selected_features'],b['selected_features'],meta['p'])
                        else:
                            # The original records contain top-rank identifiers,
                            # but not surviving weight values. Do not assert a
                            # meaningful learned ranking from an all-one fallback
                            # or an unidentifiable internal uniform ranking.
                            ja=ku=np.nan
                            reason=('fixed conductance' if condition=='fixed_conductance' else
                                    'root-leaf fallback' if min(a['nodes'],b['nodes'])<=1 else
                                    'surviving weight degeneracy not identifiable from saved rank identifiers')
                        pairs.append(dict(dataset=meta['dataset'],condition=condition,repeat=repeat,
                            fold_a=a['fold'],fold_b=b['fold'],feature_kind=kind,
                            jaccard=ja,kuncheva=ku,kuncheva_not_applicable_reason=reason,
                            universe_features=meta['p'],statistical_scope='ten dependent within-seed fold pairs; descriptive'))
    output=root/'tables';output.mkdir(exist_ok=True)
    pd.DataFrame(masks).to_csv(output/'rq2_fixed_uncertain_subset_samples.csv',index=False)
    boundary=pd.DataFrame(boundary);boundary.to_csv(output/'rq2_fixed_uncertain_subset_results.csv',index=False,na_rep='N/A')
    pair_frame=pd.DataFrame(pairs);pair_frame.to_csv(output/'rq4_within_seed_feature_pairs.csv',index=False,na_rep='N/A')
    seed_rows=[]
    for key,group in pair_frame.groupby(['dataset','condition','feature_kind','repeat'],sort=True):
        for metric in ['jaccard','kuncheva']:
            values=group[metric].dropna().tolist()
            seed_rows.append(dict(dataset=key[0],condition=key[1],feature_kind=key[2],repeat=key[3],
                metric=metric,value=fmean(values) if values else np.nan,comparable_fold_pairs=len(values),
                total_fold_pairs=len(group)))
    seed_frame=pd.DataFrame(seed_rows);seed_frame.to_csv(output/'rq4_within_seed_stability_means.csv',index=False,na_rep='N/A')
    summaries=[]
    for key,group in seed_frame.groupby(['dataset','condition','feature_kind','metric'],sort=True):
        values=group.value.dropna().tolist()
        summaries.append(dict(dataset=key[0],condition=key[1],feature_kind=key[2],metric=key[3],
            mean=fmean(values) if values else np.nan,sample_sd=stdev(values) if len(values)>1 else np.nan,
            available_seed_means=len(values),expected_seeds=3,
            interval_scope='No confidence interval from dependent fold-pair pseudo-replication'))
    pd.DataFrame(summaries).to_csv(output/'rq4_stability_seed_summary.csv',index=False,na_rep='N/A')
    mechanism=pd.DataFrame(mechanisms);mechanism.to_csv(output/'rq1_rq3_search_and_energy_audit.csv',index=False,na_rep='N/A')
    residual=mechanism.energy_balance_identity_residual.dropna()
    if len(residual) and np.max(np.abs(residual))>1e-12:raise ValueError('Equal-conductance energy/balance identity failed')
    evidence=[
      dict(question='RQ1/H1',status='Partial descriptive evidence; hypothesis not confirmed',
           measured='Full-feature screening and fine soft-search counters; original six-method dedicated serial timing',
           limitation='Paired serial timing of conductance/filtering ablation not measured; no original prespecified equivalence margin; do not use parallel fit_seconds'),
      dict(question='RQ2/H2',status='Post-hoc clean uncertain-subset evidence; broad hypothesis not confirmed',
           measured='Fixed ASCC top-two margin <=0.2; same sample mask for the same-growth routing/pruning 2x2; six scores, ECE10 and Brier',
           limitation='A probability-margin proxy is not true boundary membership; corruption study has no matched hard-route arm; soft/hard both conserve mass'),
      dict(question='RQ3/H3',status='Energy/balance redundancy must qualify interpretation',
           measured='No-energy ablation, measured energy-depth grid and structural quantities; equal-branch algebra identity',
           limitation='Equal fixed branch conductances make E=(1+B)/2; no independent physical or hardware-energy saving evidence'),
      dict(question='RQ4/H4',status='Split-feature evidence available; effective-conductance hypothesis not confirmed',
           measured='Within-seed Jaccard; Kuncheva only for valid equal nonempty subsets in the original common feature universe; three-seed descriptive SD',
           limitation='Saved top-rank identifiers do not certify nonuniform surviving weights; such effective rankings remain N/A, not perfectly stable; fold pairs are dependent')]
    pd.DataFrame(evidence).to_csv(output/'research_question_evidence_scope.csv',index=False)
    return dict(protocol=PROTOCOL,post_hoc=True,models_fitted=0,original_predictions_changed=False,
                uncertain_subset_groups=len(boundary),within_seed_pair_rows=len(pair_frame),
                maximum_energy_balance_identity_residual=float(np.max(np.abs(residual))) if len(residual) else None)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path)
    print(json.dumps(build(parser.parse_args().root),ensure_ascii=False))
