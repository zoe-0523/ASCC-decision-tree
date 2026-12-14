"""Update original figure names using current numerical tables and grids.

Six algorithms and six requested metrics share one ordering. Bar heights,
error bars and heatmap cells are checked against their exported numerical
values before saving. No reference-paper scores are used.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from comparison_tables import validate_results
from study_contract import ALGORITHMS,METRICS

TITLES=('Accuracy','Precision macro','Recall macro','F1-score macro','Specificity macro','Sensitivity macro')
COLORS=['#b64a50','#4e91b5','#dcad44','#4e9b78','#a17a53','#65a9aa']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,
    'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none','savefig.dpi':250})


def save_figure(fig,root,name,data):
    root=Path(root);figures=root/'figures';numeric=root/'tables/plot_data'
    figures.mkdir(parents=True,exist_ok=True);numeric.mkdir(parents=True,exist_ok=True)
    has_ewdt='model' in data and 'EWDT' in set(data['model'])
    if has_ewdt:
        fig.text(.5,-.012,'EWDT: paper-based high-dimensional reproduction with a predefined SVD-to-attribute mapping.',
                 ha='center',fontsize=7.5,color='#444444')
    if 'error_type' in data:
        definitions=list(dict.fromkeys(data['error_type'].dropna().astype(str)))
        if definitions:
            fig.text(.5,-.045 if has_ewdt else -.012,'Error bars: '+'; '.join(definitions),
                     ha='center',fontsize=7.5,color='#444444')
    data.to_csv(numeric/(name+'.csv'),index=False,na_rep='N/A')
    for extension in ['png','pdf','svg']:
        fig.savefig(figures/(name+'.'+extension),bbox_inches='tight',facecolor='white')
    plt.close(fig)
    return figures/(name+'.png')


def complete_bar_limits(ax,means,errors):
    lower=float(np.min(means-errors));upper=float(np.max(means+errors))
    ax.set_ylim(min(0.,lower-.02),max(1.,upper+.02))
    ax.set_ylabel('Score')


def performance(frame,datasets,root,dataset=None):
    validate_results(frame,datasets)
    means=frame.groupby(['dataset','model'])[list(METRICS)].mean()
    fig,axes=plt.subplots(2,3,figsize=(13.8,8.4),layout='constrained');exports=[]
    for ax,metric,title in zip(axes.flat,METRICS,TITLES):
        if dataset is None:
            matrix=means[metric].unstack().reindex(index=datasets,columns=ALGORITHMS)
            values=matrix.mean(axis=0).to_numpy();errors=matrix.std(axis=0,ddof=1).to_numpy()/np.sqrt(len(datasets))
            error_type='SEM across fifteen dataset means'
        else:
            subset=frame[frame.dataset==dataset].groupby('model')[metric]
            values=subset.mean().reindex(ALGORITHMS).to_numpy();errors=subset.std(ddof=1).reindex(ALGORITHMS).to_numpy()
            error_type='sample SD of three complete OOF repetitions'
        bars=ax.bar(np.arange(len(ALGORITHMS)),values,yerr=errors,color=COLORS,capsize=3,width=.72)
        np.testing.assert_array_equal([bar.get_height() for bar in bars],values)
        complete_bar_limits(ax,values,errors)
        ax.set_xticks(range(len(ALGORITHMS)),ALGORITHMS,rotation=48,ha='right',fontsize=8)
        ax.set_title(title);ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
        for model,value,error in zip(ALGORITHMS,values,errors):
            exports.append(dict(dataset='all_dataset_equal_mean' if dataset is None else dataset,
                                model=model,metric=metric,value=value,error=error,error_type=error_type))
    fig.suptitle(('Across all fifteen datasets' if dataset is None else dataset)+
        ' | six single decision trees\nSensitivity equals Recall under the same macro definition',fontsize=12)
    name='G01_performance' if dataset is None else 'D_'+dataset+'_01_metrics'
    return save_figure(fig,root,name,pd.DataFrame(exports))


def validate_joint(frame):
    needed={'dataset','repeat','kind','first','second',*METRICS}
    if not needed.issubset(frame.columns):raise ValueError('Incomplete joint sensitivity fields')
    if frame.duplicated(['dataset','repeat','kind','first','second']).any():raise ValueError('Duplicate sensitivity grid point')
    values=frame[list(METRICS)].to_numpy()
    if not np.isfinite(values).all() or np.any(values<0) or np.any(values>1):raise ValueError('Invalid sensitivity metric')
    if not np.array_equal(frame.recall_macro.to_numpy(),frame.sensitivity_macro.to_numpy()):
        raise ValueError('Sensitivity and Recall definitions do not agree')
    pairs={'K_beta':{(k,b) for k in [4,8,16,32,64] for b in [1.,2.,5.,10.,20.]},
           'energy_depth':{(e,d) for e in [0.,.001,.01,.05,.1] for d in [2,3,4,5]}}
    for dataset in frame.dataset.unique():
        subset=frame[frame.dataset==dataset]
        if set(subset.repeat)!=set(range(3)) or set(subset.kind)!=set(pairs):raise ValueError('Missing sensitivity repetition or parameter pair')
        for repeat in range(3):
            for kind,expected in pairs.items():
                points=subset[(subset.repeat==repeat)&(subset.kind==kind)]
                if len(points)!=len(expected) or set(points[['first','second']].itertuples(index=False,name=None))!=expected:
                    raise ValueError('Missing measured joint-grid points')


def joint(frame,root,dataset=None):
    if dataset is not None:frame=frame[frame.dataset==dataset].copy()
    validate_joint(frame)
    if dataset is None and frame.dataset.nunique()!=15:raise ValueError('Global sensitivity figure requires all fifteen datasets')
    fig,axes=plt.subplots(2,2,figsize=(11.8,9.2),layout='constrained');exports=[]
    for row,kind in enumerate(['K_beta','energy_depth']):
        points=frame[frame.kind==kind]
        # First aggregate the three validation repeats inside each dataset;
        # then give each dataset equal weight in a global panel.
        per_dataset=points.groupby(['dataset','first','second'])[list(METRICS)].mean()
        for col,metric in enumerate(['accuracy','f1_macro']):
            grid=per_dataset[metric].groupby(['first','second']).mean().unstack().sort_index().sort_index(axis=1)
            values=grid.to_numpy();ax=axes[row,col]
            low,high=float(values.min()),float(values.max())
            if high-low<.04:
                midpoint=(low+high)/2;low=max(0.,midpoint-.02);high=min(1.,midpoint+.02)
            im=ax.imshow(values,origin='lower',aspect='auto',cmap='YlGnBu',vmin=low,vmax=high)
            np.testing.assert_array_equal(np.asarray(im.get_array()),values)
            ax.set_xticks(range(len(grid.columns)),[f'{v:g}' for v in grid.columns])
            ax.set_yticks(range(len(grid.index)),[f'{v:g}' for v in grid.index])
            ax.set_xlabel('Routing steepness beta' if kind=='K_beta' else 'Maximum depth')
            ax.set_ylabel('Candidate budget K' if kind=='K_beta' else 'Energy coefficient')
            ax.set_title(('K x beta' if kind=='K_beta' else 'Energy x depth')+' | '+('Accuracy' if metric=='accuracy' else 'Macro-F1'))
            best=np.isclose(values,values.max(),rtol=0,atol=1e-12)
            for i,first in enumerate(grid.index):
                for j,second in enumerate(grid.columns):
                    value=values[i,j]
                    ax.text(j,i,f'{value:.3f}',ha='center',va='center',fontsize=8.5,
                            color='white' if value>low+.62*(high-low) else '#17242c')
                    if best[i,j]:ax.add_patch(Rectangle((j-.47,i-.47),.94,.94,fill=False,edgecolor='#e37c35',linewidth=1.6))
                    exports.append(dict(dataset='all_dataset_equal_mean' if dataset is None else dataset,
                                        kind=kind,metric=metric,first=first,second=second,value=value,is_best=bool(best[i,j])))
            fig.colorbar(im,ax=ax,shrink=.88,label='Validation score')
    fig.suptitle(('Across all fifteen datasets' if dataset is None else dataset)+
        '\nTraining-only validation; three fixed splits; minimum equivalent leaf samples=2; no pruning'+
        '\nPer-panel color scales; orange outlines mark all unrounded tied maxima',fontsize=11)
    name='S01_joint_2D_global' if dataset is None else 'S02_'+dataset+'_joint_2D'
    return save_figure(fig,root,name,pd.DataFrame(exports))


def sensitivity_from_raw(execution_root,dataset):
    import json
    rows=[]
    for path in (Path(execution_root)/'results/sensitivity').glob(dataset+'__*.json'):
        panel=json.loads(path.read_text())
        rows.extend(dict(dataset=dataset,repeat=panel['repeat'],kind=panel['kind'],**v) for v in panel['values'])
    frame=pd.DataFrame(rows);validate_joint(frame)
    return frame


def single_factor(frame,root,dataset=None):
    if dataset is not None:frame=frame[frame.dataset==dataset].copy()
    validate_joint(frame)
    if dataset is None and frame.dataset.nunique()!=15:raise ValueError('Global curves require fifteen datasets')
    fig,axes=plt.subplots(1,2,figsize=(11.8,4.8),layout='constrained');exports=[]
    base=frame[frame.kind=='K_beta']
    for ax,parameter,subset,xkey in [(axes[0],'K (beta=5)',base[base.second==5.],'first'),
                                    (axes[1],'beta (K=16)',base[base['first']==16],'second')]:
        for metric,marker,style in [('accuracy','o','-'),('f1_macro','s','--')]:
            per_dataset=subset.groupby(['dataset',xkey])[metric].mean().unstack(0)
            if dataset is None:
                mean=per_dataset.mean(axis=1);error=per_dataset.std(axis=1,ddof=1)/np.sqrt(15)
                error_type='SEM across fifteen dataset means'
            else:
                by_level=subset.groupby(xkey)[metric]
                mean=by_level.mean();error=by_level.std(ddof=1)
                error_type='sample SD across three training-validation splits'
            artist=ax.errorbar(mean.index.to_numpy(),mean.to_numpy(),yerr=error.to_numpy(),
                fmt=marker+style,color=COLORS[0] if metric=='accuracy' else COLORS[1],capsize=3,
                label='Accuracy' if metric=='accuracy' else 'Macro-F1')
            np.testing.assert_array_equal(artist.lines[0].get_ydata(),mean.to_numpy())
            for level,value,err in zip(mean.index,mean,error):
                exports.append(dict(dataset='all_dataset_equal_mean' if dataset is None else dataset,
                    parameter=parameter,level=level,metric=metric,value=value,error=err,error_type=error_type))
        ax.set_xscale('log',base=2) if xkey=='first' else None
        levels=sorted(subset[xkey].unique());ax.set_xticks(levels,[f'{v:g}' for v in levels])
        ax.set_xlabel(parameter);ax.set_ylabel('Validation score');ax.legend(fontsize=8);ax.grid(alpha=.18)
        measured=np.array([r['value'] for r in exports if r['parameter']==parameter])
        uncertainty=np.array([r['error'] for r in exports if r['parameter']==parameter])
        complete_bar_limits(ax,measured,uncertainty)
        ax.set_ylabel('Validation score')
    fig.suptitle(('Across all fifteen datasets' if dataset is None else dataset)+
        '\nOne-factor slices of measured K x beta grid; training-only validation',fontsize=11)
    return save_figure(fig,root,'G08_single_factor' if dataset is None else 'S03_'+dataset+'_single_factor',pd.DataFrame(exports))


def joint_surface_and_contours(frame,root,dataset=None):
    if dataset is not None:frame=frame[frame.dataset==dataset].copy()
    validate_joint(frame)
    if dataset is None and frame.dataset.nunique()!=15:raise ValueError('Global surfaces require fifteen datasets')
    outputs=[]
    for mode in ['surface','contours']:
        fig=plt.figure(figsize=(13.8,10.2),layout=None if mode=='surface' else 'constrained');exports=[]
        if mode=='surface':fig.subplots_adjust(left=.08,right=.95,bottom=.07,top=.85,wspace=.18,hspace=.25)
        for index,(kind,metric) in enumerate([(k,m) for k in ['K_beta','energy_depth'] for m in ['accuracy','f1_macro']],1):
            part=frame[frame.kind==kind]
            per_dataset=part.groupby(['dataset','first','second'])[metric].mean()
            grid=per_dataset.groupby(['first','second']).mean().unstack().sort_index().sort_index(axis=1)
            z=grid.to_numpy();x,y=np.meshgrid(np.arange(len(grid.columns)),np.arange(len(grid.index)))
            if mode=='surface':
                ax=fig.add_subplot(2,2,index,projection='3d')
                ax.plot_surface(x,y,z,cmap='YlGnBu',edgecolor='#647880',linewidth=.35,alpha=.85)
                ax.scatter(x.ravel(),y.ravel(),z.ravel(),s=10,color='#a14942',depthshade=False)
                # Explicit 2D placement prevents 3D z-labels being cropped by
                # PDF/SVG tight-bounding-box calculations.
                ax.text2D(.01,.80,'Validation score',transform=ax.transAxes,rotation=90,fontsize=8)
                ax.view_init(elev=26,azim=-130)
                ax.set_box_aspect((1.1,1.,.7),zoom=.85);ax.tick_params(axis='z',labelsize=7)
            else:
                ax=fig.add_subplot(2,2,index)
                if np.ptp(z)>1e-12:
                    levels=np.linspace(float(z.min()),float(z.max()),9)
                    artist=ax.contourf(x,y,z,levels=levels,cmap='YlGnBu')
                    lines=ax.contour(x,y,z,levels=levels[1:-1:2],colors='#4b636f',linewidths=.55)
                    ax.clabel(lines,inline=True,fontsize=7,fmt='%.3f')
                else:artist=ax.pcolormesh(x,y,z,cmap='YlGnBu',shading='nearest',vmin=max(0.,float(z.min())-.02),vmax=min(1.,float(z.max())+.02))
                ax.scatter(x.ravel(),y.ravel(),s=9,color='#a14942');fig.colorbar(artist,ax=ax,shrink=.8,label='Validation score')
            ax.set_xlabel('Routing steepness beta' if kind=='K_beta' else 'Maximum depth',fontsize=8)
            ax.set_ylabel('Candidate budget K' if kind=='K_beta' else 'Energy coefficient',fontsize=8)
            ax.set_xticks(np.arange(len(grid.columns)),[f'{v:g}' for v in grid.columns],fontsize=7)
            ax.set_yticks(np.arange(len(grid.index)),[f'{v:g}' for v in grid.index],fontsize=7)
            ax.set_title(('K x beta' if kind=='K_beta' else 'Energy x depth')+' | '+('Accuracy' if metric=='accuracy' else 'Macro-F1'),fontsize=10)
            exports.extend(dict(dataset='all_dataset_equal_mean' if dataset is None else dataset,
                kind=kind,metric=metric,first=first,second=second,value=float(z[i,j]))
                for i,first in enumerate(grid.index) for j,second in enumerate(grid.columns))
        fig.suptitle(('Across all fifteen datasets' if dataset is None else dataset)+
            '\nMeasured training-only grid; tested parameter levels displayed at equal spacing\n'+
            ('Surfaces connect grid points for display only' if mode=='surface' else 'Contour interpolation is for display only'),fontsize=11)
        name=('S04_global_' if dataset is None else 'S04_'+dataset+'_')+mode
        outputs.append(save_figure(fig,root,name,pd.DataFrame(exports)))
    return outputs
