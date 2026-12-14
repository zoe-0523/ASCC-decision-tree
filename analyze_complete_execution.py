"""Update the original engineering table layout from one complete execution.

Every numerical output comes from current raw predictions. Original ensemble
tables and scores are not mixed into the six-single-tree study. No output
directory is created until the complete prediction/ablation/grid audit passes.
"""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support,log_loss,roc_auc_score
from audit_execution import audit,join_oof
from comparison_tables import validate_results,build_tables,best_and_second
from study_contract import ALGORITHMS,METRICS
from paired_statistics import (friedman_nemenyi,exact_paired_wilcoxon,holm_adjust,
                               dataset_bootstrap_mean_interval,best_middle_worst,TOLERANCE)


def secondary_scores(y,prob):
    pred=prob.argmax(axis=1);k=prob.shape[1];labels=np.arange(k)
    p,r,f,_=precision_recall_fscore_support(y,pred,labels=labels,average='weighted',zero_division=0)
    confidence=prob.max(axis=1);correct=pred==y;bins=np.minimum((confidence*10).astype(int),9)
    ece=0.
    for b in range(10):
        selected=bins==b
        if selected.any():ece+=selected.mean()*abs(correct[selected].mean()-confidence[selected].mean())
    auc=(roc_auc_score(y,prob[:,1]) if k==2 else roc_auc_score(y,prob,multi_class='ovr',average='macro',labels=labels))
    return dict(precision_weighted=float(p),recall_weighted=float(r),f1_weighted=float(f),
                log_loss=float(log_loss(y,prob,labels=labels)),
                brier=float(np.mean(np.sum((prob-np.eye(k)[y])**2,axis=1))),ece=float(ece),auroc=float(auc))


def descriptive_counts(y,prob,classes,context):
    prediction=prob.argmax(axis=1);rows=[]
    for c,label in enumerate(classes):
        positive=y==c;predicted=prediction==c
        tp=int(np.sum(positive&predicted));fn=int(np.sum(positive&~predicted))
        fp=int(np.sum(~positive&predicted));tn=int(np.sum(~positive&~predicted))
        precision=tp/(tp+fp) if tp+fp else 0.;recall=tp/(tp+fn) if tp+fn else 0.
        specificity=tn/(tn+fp) if tn+fp else 0.
        f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.
        rows.append(dict(**context,class_label=label,TP=tp,TN=tn,FP=fp,FN=fn,
                         precision=precision,recall=recall,f1=f1,specificity=specificity,sensitivity=recall))
    return rows


def create_main_tables(root,inventory,oof_rows):
    datasets=[m['dataset'] for m in inventory];frame=pd.DataFrame(oof_rows)
    validate_results(frame,datasets)
    frame=frame.sort_values(['dataset','model','repeat'],kind='stable').reset_index(drop=True)
    fold_rows=[];class_rows=[];predictions=[];selections=[];audit_rows=[]
    for meta in inventory:
        data=pd.read_csv(root/'data'/meta['file'],header=None)
        classes,y=np.unique(data.iloc[:,-1].astype(str),return_inverse=True)
        for model in ALGORITHMS:
            folder='main' if model in ['ASCC','C4.5','ID3'] else 'literature'
            for repeat in range(3):
                rows=[]
                for fold in range(5):
                    path=root/'results'/folder/f"{meta['dataset']}__r{repeat}f{fold}__{model}.json"
                    row=json.loads(path.read_text());rows.append(row)
                    base=dict(dataset=meta['dataset'],model=model,repeat=repeat,fold=fold)
                    record={**base,**row['metrics']}
                    for key in ['nodes','leaves','max_depth']:record[key]=row[key]
                    record['growth_n']=row.get('growth_n',meta['n']-len(row['test_indices']))
                    record['pruning_n']=row.get('pruning_n',0)
                    mechanism=dict(**base)
                    for key,value in row.get('audit',{}).items():
                        if isinstance(value,(int,float,bool)):mechanism['audit_'+key]=value
                    if row['model']=='ASCC':audit_rows.append(mechanism)
                    fold_rows.append(record)
                    selections.append(dict(**base,parameters=json.dumps(row['params'],sort_keys=True),
                                           inner_search=json.dumps(row['tuning'],sort_keys=True)))
                prob,scores=join_oof(rows,y,len(classes));extended=secondary_scores(y,prob)
                selected=(frame.dataset==meta['dataset'])&(frame.model==model)&(frame.repeat==repeat)
                for key,value in extended.items():frame.loc[selected,key]=value
                base=dict(dataset=meta['dataset'],model=model,repeat=repeat)
                class_rows.extend(descriptive_counts(y,prob,classes,base))
                for index in range(len(y)):
                    record=dict(**base,sample_index=index+1,true_class=classes[y[index]],
                                predicted_class=classes[prob[index].argmax()])
                    record.update({f'probability_class_{label}':prob[index,c] for c,label in enumerate(classes)})
                    # Store per-dataset files so multiclass column sets remain
                    # complete and do not introduce inapplicable blank columns.
                    predictions.append(record)
    output=root/'tables';output.mkdir(exist_ok=True)
    keys=[*METRICS,'precision_weighted','recall_weighted','f1_weighted','log_loss','brier','ece','auroc']
    if not np.isfinite(frame[keys].to_numpy()).all():raise ValueError('Nonfinite OOF summary')
    frame.to_csv(output/'main_oof_repeat_results.csv',index=False)
    pd.DataFrame(fold_rows).to_csv(output/'main_fold_results.csv',index=False)
    from tree_complexity import write_tables
    write_tables(pd.DataFrame(fold_rows),datasets,output)
    pd.DataFrame(audit_rows).to_csv(output/'ascc_mechanism_quantities.csv',index=False)
    pd.DataFrame(class_rows).to_csv(output/'main_per_class.csv',index=False)
    pd.DataFrame(selections).to_csv(output/'selected_parameters.csv',index=False)
    for meta in inventory:
        rows=[p for p in predictions if p['dataset']==meta['dataset']]
        pd.DataFrame(rows).to_csv(output/(meta['dataset']+'__OOF_predictions.csv'),index=False)
    summary=frame.groupby(['dataset','model'])[keys].agg(['mean','std'])
    summary.columns=['_'.join(c) for c in summary.columns]
    summary.reset_index().to_csv(output/'main_dataset_summary.csv',index=False)
    data_rows=[]
    for number,meta in enumerate(inventory,1):
        data_rows.append(dict(dataset_id=f'D{number:02}',dataset=meta['dataset'],input_file=meta['file'],
             samples=meta['n'],features=meta['p'],classes=meta['classes'],missing=meta['missing'],
             class_counts=json.dumps(meta['class_counts'],ensure_ascii=False,sort_keys=True),sha256=meta['sha256']))
    pd.DataFrame(data_rows).to_csv(output/'data_inventory.csv',index=False)
    # The secondary weighted-F1 table follows the reference's definition and
    # remains distinct from the requested primary Macro-F1 comparison.
    weighted=[]
    for dataset in datasets:
        mean=summary.loc[dataset,'f1_weighted_mean'].reindex(ALGORITHMS)
        sd=summary.loc[dataset,'f1_weighted_std'].reindex(ALGORITHMS)
        first,second=best_and_second(mean.to_numpy())
        weighted.extend(dict(dataset=dataset,model=m,mean=float(mean[m]),std=float(sd[m]),
                             is_best=bool(first[i]),is_second=bool(second[i])) for i,m in enumerate(ALGORITHMS))
    pd.DataFrame(weighted).to_csv(output/'secondary_weighted_f1_table.csv',index=False)
    build_tables(output/'main_oof_repeat_results.csv',root/'results/data_inventory.json',output)
    return frame


def create_statistical_tables(frame,datasets,output):
    comparisons=[];omnibus=[];counts=[]
    means=frame.groupby(['dataset','model'])[list(METRICS)].mean()
    for metric in METRICS:
        matrix=means[metric].unstack().reindex(index=datasets,columns=ALGORITHMS)
        values=matrix.to_numpy();stats=friedman_nemenyi(values)
        ranks=pd.DataFrame(stats['ranks'],index=datasets,columns=ALGORITHMS)
        ranks.loc['平均排名']=stats['mean_ranks'];ranks.to_csv(output/f'ranks_{metric}.csv',index_label='dataset')
        pd.DataFrame(stats['nemenyi_p_values'],index=ALGORITHMS,columns=ALGORITHMS).to_csv(output/f'nemenyi_{metric}.csv',index_label='model')
        omnibus.append({k:v for k,v in stats.items() if k not in ['ranks','mean_ranks','nemenyi_p_values']}|{'metric':metric})
        tally=best_middle_worst(values)
        counts.extend(dict(metric=metric,model=model,**{key:int(v[i]) for key,v in tally.items()}) for i,model in enumerate(ALGORITHMS))
        family=[]
        for model in ALGORITHMS[1:]:
            delta=matrix['ASCC'].to_numpy()-matrix[model].to_numpy()
            test=exact_paired_wilcoxon(delta);low,high=dataset_bootstrap_mean_interval(delta)
            family.append(dict(metric=metric,baseline=model,n_datasets=len(datasets),
                family=f'primary_macroF1_{len(ALGORITHMS)-1}_comparisons' if metric=='f1_macro' else 'exploratory_'+metric,
                mean_difference=float(delta.mean()),ci_low=low,ci_high=high,
                wins=int(np.sum(delta>TOLERANCE)),ties=int(np.sum(abs(delta)<=TOLERANCE)),
                losses=int(np.sum(delta<-TOLERANCE)),**test))
        adjusted=holm_adjust([r['p_value'] for r in family])
        for row,p in zip(family,adjusted):row.update(p_holm=float(p),reject_holm_005=bool(p<=.05))
        comparisons.extend(family)
    pd.DataFrame(omnibus).to_csv(output/'statistical_tests.csv',index=False)
    pd.DataFrame(comparisons).to_csv(output/'paired_statistical_tests.csv',index=False)
    pd.DataFrame(counts).to_csv(output/'best_middle_worst_counts.csv',index=False)


def create_ascc_tables(root,inventory,main):
    score_keys=[*METRICS,'precision_weighted','recall_weighted','f1_weighted','log_loss','brier','ece','auroc']
    outputs={}
    for folder in ['ablation','pruning_control']:
        repeated=[];folds=[]
        for meta in inventory:
            data=pd.read_csv(root/'data'/meta['file'],header=None)
            classes,y=np.unique(data.iloc[:,-1].astype(str),return_inverse=True)
            groups={}
            for path in (root/'results'/folder).glob(meta['dataset']+'__*.json'):
                row=json.loads(path.read_text());groups.setdefault((row['variant'],row['repeat']),[]).append(row)
                folds.append(dict(dataset=meta['dataset'],model=row['variant'],repeat=row['repeat'],fold=row['fold'],
                                  nodes=row['nodes'],leaves=row['leaves'],max_depth=row['max_depth'],**row['metrics']))
            for (variant,repeat),records in groups.items():
                probability,metrics=join_oof(records,y,len(classes))
                repeated.append(dict(dataset=meta['dataset'],model=variant,repeat=repeat,
                     root_leaf_fraction=float(np.mean([r['nodes']==1 for r in records])),
                     **metrics,**secondary_scores(y,probability)))
        frame=pd.DataFrame(repeated).sort_values(['dataset','model','repeat'],kind='stable').reset_index(drop=True)
        expected=270 if folder=='ablation' else 90
        if len(frame)!=expected:raise ValueError('Incomplete ASCC '+folder+' OOF results')
        summary=frame.groupby(['dataset','model'])[score_keys+['root_leaf_fraction']].agg(['mean','std'])
        summary.columns=['_'.join(c) for c in summary.columns]
        frame.to_csv(root/'tables'/(folder+'_oof_repeat_results.csv'),index=False)
        pd.DataFrame(folds).to_csv(root/'tables'/(folder+'_fold_results.csv'),index=False)
        summary.reset_index().to_csv(root/'tables'/(folder+'_dataset_summary.csv'),index=False)
        outputs[folder]=frame
    full=main[main.model=='ASCC'].copy();ablation=outputs['ablation']
    paired=[]
    for metric in METRICS:
        matrix=pd.concat([full,ablation],ignore_index=True).groupby(['dataset','model'])[metric].mean().unstack()
        family=[]
        for variant in sorted(ablation.model.unique()):
            delta=(matrix['ASCC']-matrix[variant]).to_numpy();test=exact_paired_wilcoxon(delta)
            low,high=dataset_bootstrap_mean_interval(delta)
            family.append(dict(metric=metric,variant=variant,mean_difference=float(delta.mean()),
                               ci_low=low,ci_high=high,design='fixed main-model parameters; exploratory ablation family',**test))
        for row,p in zip(family,holm_adjust([r['p_value'] for r in family])):row['p_holm']=float(p)
        paired.extend(family)
    pd.DataFrame(paired).to_csv(root/'tables/ablation_paired_tests.csv',index=False)
    same_growth_summary(root,main,outputs)


def same_growth_summary(root,main,outputs):
    frames=[]
    conditions=[('main','ASCC','soft_pruned'),('ablation','hard_route','hard_pruned'),
        ('pruning_control','no_pruning_same_growth','soft_unpruned'),
        ('pruning_control','hard_route_no_pruning_same_growth','hard_unpruned')]
    for folder,source,condition in conditions:
        frame=main if folder=='main' else outputs[folder]
        selected=frame[frame.model==source].copy();selected['condition']=condition
        frames.append(selected)
    control=pd.concat(frames,ignore_index=True)
    if (len(control)!=180 or control.duplicated(['dataset','repeat','condition']).any()
        or len(control.dataset.unique())!=15):raise ValueError('Incomplete same-growth two-by-two control')
    leaf_counts=[]
    for folder,source,condition in conditions:
        folds=pd.read_csv(root/'tables'/(folder+'_fold_results.csv'))
        for (dataset,repeat),group in folds[folds.model==source].groupby(['dataset','repeat']):
            if len(group)!=5:raise ValueError('Incomplete control tree counts')
            leaf_counts.append(dict(dataset=dataset,repeat=repeat,condition=condition,
                                   root_leaf_fraction=float(np.mean(group.nodes==1))))
    control=control.drop(columns=['root_leaf_fraction'],errors='ignore').merge(pd.DataFrame(leaf_counts),
                on=['dataset','repeat','condition'],validate='one_to_one')
    if control.root_leaf_fraction.isna().any():raise ValueError('Missing control root-leaf rates')
    keys=[*METRICS,'log_loss','brier','ece','root_leaf_fraction']
    control[['dataset','repeat','condition',*keys]].to_csv(root/'tables/pruning_control_2x2_oof.csv',index=False)
    control.groupby(['dataset','condition'])[keys].mean().reset_index().to_csv(
        root/'tables/pruning_control_2x2_summary.csv',index=False)
    effects=[]
    for metric in METRICS:
        values=control.pivot(index=['dataset','repeat'],columns='condition',values=metric)
        for (dataset,repeat),r in values.iterrows():
            effects.append(dict(dataset=dataset,repeat=repeat,metric=metric,
                soft_minus_hard_pruned=float(r.soft_pruned-r.hard_pruned),
                soft_minus_hard_unpruned=float(r.soft_unpruned-r.hard_unpruned),
                pruning_effect_soft=float(r.soft_pruned-r.soft_unpruned),
                pruning_effect_hard=float(r.hard_pruned-r.hard_unpruned),
                interaction=float((r.soft_pruned-r.soft_unpruned)-(r.hard_pruned-r.hard_unpruned))))
    pd.DataFrame(effects).to_csv(root/'tables/pruning_control_2x2_effects.csv',index=False)


def create_sensitivity_tables(root):
    records=[]
    for path in (root/'results/sensitivity').glob('*.json'):
        panel=json.loads(path.read_text())
        for point in panel['values']:
            record=dict(dataset=panel['dataset'],repeat=panel['repeat'],kind=panel['kind'],
                        first=point['first'],second=point['second'],nodes=point['nodes'])
            record.update({key:point[key] for key in METRICS});records.append(record)
    frame=pd.DataFrame(records).sort_values(['dataset','kind','repeat','first','second'],kind='stable').reset_index(drop=True)
    from render_updated_figures import validate_joint
    validate_joint(frame)
    if len(frame)!=2025 or frame.dataset.nunique()!=15:raise ValueError('All fifteen complete sensitivity experiments required')
    frame.to_csv(root/'tables/sensitivity_all_points.csv',index=False)
    summary=frame.groupby(['dataset','kind','first','second'])[list(METRICS)].agg(['mean','std'])
    summary.columns=['_'.join(c) for c in summary.columns]
    summary.reset_index().to_csv(root/'tables/sensitivity_mean.csv',index=False)
    return frame


def main(root):
    root=Path(root)
    report,rows=audit(root,require_complete=True) # Stop before emitting incomplete tables.
    inventory=json.loads((root/'results/data_inventory.json').read_text())
    frame=create_main_tables(root,inventory,rows)
    create_statistical_tables(frame,[m['dataset'] for m in inventory],root/'tables')
    create_ascc_tables(root,inventory,frame)
    create_sensitivity_tables(root)
    print('COMPLETE_REQUESTED_SINGLE_TREE_MAIN_TABLES_UPDATED',root.name,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('execution_root',type=Path)
    main(parser.parse_args().execution_root)
