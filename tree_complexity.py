"""Reference-style leaf/node/depth tables from the complete six-tree cohort."""
from pathlib import Path
import numpy as np
import pandas as pd
from study_contract import ALGORITHMS
from comparison_tables import best_and_second

QUANTITIES=('nodes','leaves','max_depth')


def summarize(frame,datasets):
    required={'dataset','model','repeat','fold',*QUANTITIES}
    if not required.issubset(frame.columns):raise ValueError('Missing tree-complexity fields')
    keys=['dataset','model','repeat','fold']
    expected={(d,m,r,f) for d in datasets for m in ALGORITHMS for r in range(3) for f in range(5)}
    actual=set(frame[keys].itertuples(index=False,name=None))
    if (len(datasets)!=15 or len(set(datasets))!=15 or actual!=expected or
            frame.duplicated(keys).any() or len(frame)!=len(expected)):
        raise ValueError('Incomplete requested-model tree-complexity cohort')
    values=frame[list(QUANTITIES)].to_numpy(dtype=float)
    if (not np.isfinite(values).all() or np.any(values!=np.floor(values)) or
            np.any(frame.nodes<frame.leaves) or np.any(frame.leaves<1) or np.any(frame.max_depth<0)):
        raise ValueError('Invalid fitted-tree counts/depths')
    if np.any((frame.max_depth==0)&((frame.nodes!=1)|(frame.leaves!=1))):
        raise ValueError('Depth-zero tree must contain one node and one leaf')
    # Each repetition contains five actual fitted outer-fold trees. Describe
    # their mean, then summarize the three repetition means; do not count
    # fifteen dependent folds as fifteen independent statistical repetitions.
    repeated=frame.groupby(['dataset','model','repeat'],as_index=False)[list(QUANTITIES)].mean()
    summary=repeated.groupby(['dataset','model'])[list(QUANTITIES)].agg(['mean','std'])
    summary.columns=['_'.join(key) for key in summary.columns]
    return repeated,summary


def write_tables(frame,datasets,output):
    repeated,summary=summarize(frame,datasets) # Guard before writing files.
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    repeated.to_csv(output/'tree_complexity_repeat_means.csv',index=False)
    summary.reset_index().to_csv(output/'tree_complexity_summary.csv',index=False)
    cells=[]
    for quantity in QUANTITIES:
        rows=[];means=[]
        for dataset in datasets:
            values=np.array([summary.loc[(dataset,m),quantity+'_mean'] for m in ALGORITHMS])
            sd=np.array([summary.loc[(dataset,m),quantity+'_std'] for m in ALGORITHMS])
            first,second=best_and_second(-values);means.append(values)
            rows.append({'dataset':dataset,**{m:f'{values[i]:.3f} ± {sd[i]:.3f}' for i,m in enumerate(ALGORITHMS)}})
            cells.extend(dict(quantity=quantity,dataset=dataset,model=m,mean=float(values[i]),std=float(sd[i]),
                is_smallest=bool(first[i]),is_second_smallest=bool(second[i])) for i,m in enumerate(ALGORITHMS))
        average=np.mean(means,axis=0)
        rows.append({'dataset':'15 datasets, equal mean',**{m:f'{average[i]:.3f}' for i,m in enumerate(ALGORITHMS)}})
        pd.DataFrame(rows).to_csv(output/f'table_tree_{quantity}.csv',index=False)
    pd.DataFrame(cells).to_csv(output/'tree_complexity_table_cells.csv',index=False)
    return repeated,summary


def render(frame,datasets,root,dataset=None):
    repeated,summary=summarize(frame,datasets)
    from render_updated_figures import plt,COLORS,save_figure
    fig,axes=plt.subplots(1,3,figsize=(14.5,5.6),layout='constrained');records=[]
    for ax,quantity,title in zip(axes,QUANTITIES,['Nodes','Leaves','Maximum depth']):
        matrix=summary[quantity+'_mean'].unstack().reindex(index=datasets,columns=ALGORITHMS)
        if dataset is None:
            mean=matrix.mean();error=matrix.std(ddof=1)/np.sqrt(15)
            definition='SEM across fifteen dataset means'
        else:
            mean=summary.loc[dataset,quantity+'_mean'].reindex(ALGORITHMS)
            error=summary.loc[dataset,quantity+'_std'].reindex(ALGORITHMS)
            definition='SD across three repetition means, each averaging five fitted trees'
        bars=ax.bar(range(len(ALGORITHMS)),mean,yerr=error,color=COLORS,capsize=3)
        np.testing.assert_array_equal([b.get_height() for b in bars],mean.to_numpy())
        ax.set_xticks(range(len(ALGORITHMS)),ALGORITHMS,rotation=48,ha='right',fontsize=8)
        ax.set_ylabel('Count' if quantity!='max_depth' else 'Edges from root')
        ax.set_title(title);ax.grid(axis='y',alpha=.15)
        ax.set_ylim(min(0.,float((mean-error).min())*1.05),max(1.,float((mean+error).max())*1.1))
        records.extend(dict(dataset=dataset or 'all_dataset_equal_mean',model=m,quantity=quantity,
            value=float(mean[m]),error=float(error[m]),error_type=definition) for m in ALGORITHMS)
    fig.suptitle((dataset or 'Fifteen datasets, equal means')+
        '\nTree size | each repetition averages its five fitted outer-fold trees',fontsize=11)
    return save_figure(fig,root,'G04_tree_size' if dataset is None else 'D_'+dataset+'_05_tree_size',pd.DataFrame(records))
