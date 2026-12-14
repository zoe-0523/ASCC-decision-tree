"""Update ablation and cost figures in the original engineering layout."""
import numpy as np
import pandas as pd
from pathlib import Path
from study_contract import ALGORITHMS,METRICS,ABLATIONS
from render_updated_figures import plt,COLORS,TITLES,save_figure,complete_bar_limits


VARIANTS=('ASCC',*ABLATIONS)
LABELS=('Full ASCC','No energy','Node-local','Fixed\nconductance','Hard routing','No complexity','No pruning')


def validate_ablation(frame,datasets):
    required={'dataset','model','repeat',*METRICS}
    if not required.issubset(frame.columns):raise ValueError('Missing ablation fields')
    keys=frame[['dataset','model','repeat']]
    expected={(d,m,r) for d in datasets for m in VARIANTS for r in range(3)}
    if len(keys)!=len(expected) or keys.duplicated().any() or set(keys.itertuples(index=False,name=None))!=expected:
        raise ValueError('Incomplete six-ablation comparison')
    values=frame[list(METRICS)].to_numpy()
    if not np.isfinite(values).all() or np.any(values<0) or np.any(values>1):raise ValueError('Invalid ablation scores')
    if not np.array_equal(frame.recall_macro,frame.sensitivity_macro):raise ValueError('Ablation recall/sensitivity mismatch')


def ablation(main,variants,datasets,root,dataset=None):
    frame=pd.concat([main[main.model=='ASCC'],variants],ignore_index=True)
    validate_ablation(frame,datasets)
    fig,axes=plt.subplots(2,3,figsize=(13.8,8.5),layout='constrained');records=[]
    for ax,metric,title in zip(axes.flat,METRICS,TITLES):
        if dataset is None:
            by_data=frame.groupby(['dataset','model'])[metric].mean().unstack().reindex(index=datasets,columns=VARIANTS)
            mean=by_data.mean();error=by_data.std(ddof=1)/np.sqrt(len(datasets));definition='SEM across dataset means'
        else:
            subset=frame[frame.dataset==dataset].groupby('model')[metric]
            mean=subset.mean().reindex(VARIANTS);error=subset.std(ddof=1).reindex(VARIANTS)
            definition='sample SD across three complete OOF repetitions'
        bars=ax.bar(range(7),mean.to_numpy(),yerr=error.to_numpy(),capsize=3,
                    color=[COLORS[0],*['#87a9ba']*6])
        np.testing.assert_array_equal([bar.get_height() for bar in bars],mean.to_numpy())
        ax.set_xticks(range(7),LABELS,rotation=45,ha='right',fontsize=7.5)
        complete_bar_limits(ax,mean.to_numpy(),error.to_numpy());ax.set_title(title);ax.grid(axis='y',alpha=.15)
        for model,value,err in zip(VARIANTS,mean,error):
            records.append(dict(dataset='all_dataset_equal_mean' if dataset is None else dataset,
                model=model,metric=metric,value=float(value),error=float(err),error_type=definition))
    fig.suptitle(('Across all fifteen datasets' if dataset is None else dataset)+
        '\nASCC ablations | inherit the selected full-model parameters for each outer fold\n'+
        'Fixed conductance also removes candidate filtering; no pruning uses a larger growth sample',fontsize=10.5)
    return save_figure(fig,root,'G06_ablation' if dataset is None else 'S20_'+dataset+'_ablation',pd.DataFrame(records))


def validate_timing(frame,datasets):
    required={'dataset','model','trial','fit_seconds','predict_seconds','execution','timing_design'}
    if not required.issubset(frame.columns):raise ValueError('Missing dedicated serial timing fields')
    keys=frame[['dataset','model','trial']]
    expected={(d,m,t) for d in datasets for m in ALGORITHMS for t in range(3)}
    if len(keys)!=len(expected) or keys.duplicated().any() or set(keys.itertuples(index=False,name=None))!=expected:
        raise ValueError('Incomplete six-model serial timing cohort')
    values=frame[['fit_seconds','predict_seconds']].to_numpy()
    if not np.isfinite(values).all() or np.any(values<=0):raise ValueError('Timing must be positive finite seconds')
    if frame.execution.nunique()!=1:raise ValueError('Do not pool timing executions')
    if set(frame.timing_design)!={'serial_selected_pipeline_no_tuning'}:raise ValueError('Parallel/tuning times are not the formal timing comparison')


def timing(frame,datasets,root,dataset=None):
    validate_timing(frame,datasets)
    fig,axes=plt.subplots(1,2,figsize=(11.6,5.1),layout='constrained');records=[]
    for ax,metric,title in zip(axes,['fit_seconds','predict_seconds'],['Training','Prediction']):
        if dataset is None:
            per_data=frame.groupby(['dataset','model'])[metric].mean().unstack().reindex(index=datasets,columns=ALGORITHMS)
            mean=per_data.mean();error=per_data.std(ddof=1)/np.sqrt(len(datasets));definition='SEM across fifteen dataset means'
        else:
            groups=frame[frame.dataset==dataset].groupby('model')[metric]
            mean=groups.mean().reindex(ALGORITHMS);error=groups.std(ddof=1).reindex(ALGORITHMS)
            definition='sample SD across three repeated timing trials on the same selected split'
        # A logarithmic time axis cannot display a nonpositive mean-SD bound.
        # Keep the arithmetic bars/SD untruncated on a linear axis in that case.
        linear=bool(np.any(mean.to_numpy()-error.to_numpy()<=0))
        bars=ax.barh(range(len(ALGORITHMS)),mean.to_numpy(),xerr=error.to_numpy(),color=COLORS,capsize=3)
        np.testing.assert_array_equal([bar.get_width() for bar in bars],mean.to_numpy())
        ax.set_yticks(range(len(ALGORITHMS)),ALGORITHMS);ax.invert_yaxis()
        if not linear:ax.set_xscale('log')
        else:ax.set_xlim(min(0.,float((mean-error).min())*1.05),float((mean+error).max())*1.1)
        ax.set_xlabel('Time (s)'+(' | linear axis; full mean +/- SD' if linear else ' | logarithmic axis'))
        ax.set_title(title);ax.grid(axis='x',alpha=.16)
        for model,value,err in zip(ALGORITHMS,mean,error):
            records.append(dict(dataset='all_dataset_equal_mean' if dataset is None else dataset,
                model=model,quantity=metric,value=float(value),error=float(err),unit='s',error_type=definition))
    fig.suptitle(('Across all fifteen datasets' if dataset is None else dataset)+
        '\nDedicated serial timing; training preprocessing included; tuning excluded; warm JVM',fontsize=11)
    return save_figure(fig,root,'G03_runtime' if dataset is None else 'D_'+dataset+'_06_time',pd.DataFrame(records))


def make_timing_tables(frame,datasets,root):
    validate_timing(frame,datasets);output=Path(root)/'tables';output.mkdir(parents=True,exist_ok=True)
    # The dedicated benchmark owns serial_timing.csv. Rewriting that input
    # after parsing can change floating-point tails on each rendering pass.
    # Only regenerate the derived summaries here.
    summary=frame.groupby(['dataset','model'])[['fit_seconds','predict_seconds']].agg(['mean','std'])
    summary.columns=['_'.join(c) for c in summary.columns]
    summary.reset_index().to_csv(output/'serial_timing_summary.csv',index=False)
    mean_rows=summary.groupby('model').mean().reindex(ALGORITHMS)
    # Mean of per-dataset SDs is not a pooled SD, so do not print it as one.
    mean_rows=mean_rows[['fit_seconds_mean','predict_seconds_mean']].reset_index()
    mean_rows.to_csv(output/'serial_timing_dataset_equal_average.csv',index=False)
