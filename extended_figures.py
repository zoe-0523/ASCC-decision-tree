"""Additional retained chart types, all from the current numerical tables."""
from pathlib import Path
import numpy as np
import pandas as pd
from study_contract import ALGORITHMS,METRICS
from render_updated_figures import plt,COLORS,save_figure,complete_bar_limits


def macro_panels(root,datasets):
    frame=pd.read_csv(Path(root)/'tables/main_oof_repeat_results.csv')
    matrix=frame.groupby(['dataset','model']).f1_macro.mean().unstack().reindex(index=datasets,columns=ALGORITHMS)
    fig,ax=plt.subplots(figsize=(9.5,7.5),layout='constrained');values=matrix.to_numpy()
    im=ax.imshow(values,cmap='YlGnBu',vmin=0,vmax=1,aspect='auto')
    np.testing.assert_array_equal(np.asarray(im.get_array()),values)
    ax.set_xticks(range(6),ALGORITHMS,rotation=30,ha='right');ax.set_yticks(range(15),datasets)
    for i in range(15):
        for j in range(6):ax.text(j,i,f'{values[i,j]:.3f}',ha='center',va='center',fontsize=8,color='white' if values[i,j]>.7 else '#26313b')
    fig.colorbar(im,ax=ax,label='Macro-F1');ax.set_title('Three complete OOF repetitions | dataset means')
    out=matrix.rename_axis(index='dataset',columns='model').stack().rename('value').reset_index()
    save_figure(fig,root,'G02_macroF1_heatmap',out)
    fig,ax=plt.subplots(figsize=(13.5,5.8),layout='constrained');rows=[]
    for m,color in zip(ALGORITHMS,COLORS):
        group=frame[frame.model==m].groupby('dataset').f1_macro
        mean=group.mean().reindex(datasets);sd=group.std(ddof=1).reindex(datasets)
        ax.errorbar(range(15),mean,yerr=sd,label=m,color=color,marker='o',markersize=3,capsize=2,linewidth=1)
        rows.extend(dict(dataset=d,model=m,value=float(mean[d]),error=float(sd[d]),error_type='sample SD of three OOF repetitions') for d in datasets)
    ax.set_xticks(range(15),datasets,rotation=48,ha='right',fontsize=8);ax.set_ylabel('Macro-F1')
    complete_bar_limits(ax,np.array([r['value'] for r in rows]),np.array([r['error'] for r in rows]))
    ax.legend(ncol=6,loc='lower center',bbox_to_anchor=(.5,1.09),fontsize=8,frameon=False);ax.grid(axis='y',alpha=.15)
    ax.set_title('All fifteen datasets | measured Macro-F1 with sample SD')
    save_figure(fig,root,'G02b_macroF1_curves',pd.DataFrame(rows))


def statistics(root):
    root=Path(root);ranks=pd.read_csv(root/'tables/ranks_f1_macro.csv').set_index('dataset').loc['平均排名'].reindex(ALGORITHMS)
    test=pd.read_csv(root/'tables/statistical_tests.csv').set_index('metric').loc['f1_macro']
    fig,axes=plt.subplots(1,2,figsize=(12.5,5.2),layout='constrained')
    order=np.argsort(ranks.to_numpy());axes[0].barh(range(6),ranks.iloc[order],color=np.array(COLORS)[order])
    axes[0].set_yticks(range(6),np.array(ALGORITHMS)[order]);axes[0].invert_yaxis()
    axes[0].set_xlim(0,6);axes[0].set_xlabel('Average rank (lower is better)')
    counts=pd.read_csv(root/'tables/best_middle_worst_counts.csv');counts=counts[counts.metric=='f1_macro'].set_index('model').reindex(ALGORITHMS)
    left=np.zeros(6)
    for key,color in [('best','#4e9b78'),('middle','#a9b9c7'),('worst','#b64a50')]:
        axes[1].barh(range(6),counts[key],left=left,color=color,label=key);left+=counts[key].to_numpy()
    axes[1].set_yticks(range(6),ALGORITHMS);axes[1].invert_yaxis();axes[1].set_xlim(0,15)
    axes[1].set_xlabel('Dataset count');axes[1].legend(fontsize=8, loc='lower center', bbox_to_anchor=(.5,1.01), ncol=3, frameon=False)
    fig.suptitle('Macro-F1 | 15 datasets as inference units\n'+
        f"Friedman p={test.friedman_p:.4g}; Nemenyi CD={test.nemenyi_critical_difference:.3f}\n"+
        'Tied best counted for each tied method; all-tied datasets count as best only',fontsize=10)
    out=counts.reset_index();out['mean_rank']=[ranks[m] for m in out.model]
    save_figure(fig,root,'G05_average_ranks',out)
    paired=pd.read_csv(root/'tables/paired_statistical_tests.csv');paired=paired[paired.metric=='f1_macro']
    fig,ax=plt.subplots(figsize=(9.8,5.4),layout='constrained')
    for i,r in enumerate(paired.itertuples()):
        ax.plot([r.ci_low,r.ci_high],[i,i],color=COLORS[0]);ax.plot(r.mean_difference,i,'o',color=COLORS[0])
        ax.text(max(r.ci_high,.0)+.005,i,f'Holm p={r.p_holm:.4g}',va='center',fontsize=8)
    ax.axvline(0,ls=':',color='#777');ax.set_yticks(range(5),paired.baseline);ax.invert_yaxis()
    ax.set_xlabel('ASCC minus baseline Macro-F1');ax.set_title('Paired effects | dataset bootstrap 95% interval\nPrimary family: five exact paired Wilcoxon tests, Holm adjustment')
    ax.margins(x=.28);save_figure(fig,root,'G05b_paired_effects',paired)


def robustness(root,datasets,dataset=None):
    frame=pd.read_csv(Path(root)/'tables/robustness.csv')
    if dataset is not None:frame=frame[frame.dataset==dataset]
    fig,axes=plt.subplots(1,2,figsize=(11.7,5),layout='constrained');records=[]
    for ax,kind in zip(axes,['missing','gaussian_noise']):
        for model,color in zip(ALGORITHMS,COLORS):
            part=frame[(frame.model==model)&(frame.kind==kind)]
            by_dataset=part.groupby(['dataset','level']).f1_macro.mean().unstack(0)
            if dataset is None:mean=by_dataset.mean(axis=1);error=by_dataset.std(axis=1,ddof=1)/np.sqrt(15);definition='SEM across dataset means'
            else:
                g=part.groupby('level').f1_macro;mean=g.mean();error=g.std(ddof=1);definition='SD across three fold-zero tests'
            ax.errorbar(mean.index,mean,yerr=error,marker='o',markersize=3,capsize=2,label=model,color=color,linewidth=1)
            records.extend(dict(dataset=dataset or 'all_dataset_equal_mean',kind=kind,model=model,level=l,
                value=float(v),error=float(e),error_type=definition) for l,v,e in zip(mean.index,mean,error))
        ax.set_xlabel('Missing proportion' if kind=='missing' else 'Noise SD / outer-training feature SD')
        ax.set_ylabel('Held-out Macro-F1');ax.set_title(kind.replace('_',' ').title());ax.grid(alpha=.15)
        points=[r for r in records if r['kind']==kind];complete_bar_limits(ax,np.array([r['value'] for r in points]),np.array([r['error'] for r in points]));ax.set_ylabel('Held-out Macro-F1')
    axes[1].legend(fontsize=8);fig.suptitle((dataset or 'Fifteen datasets, equal means')+
        '\nOuter fold zero only; three repetitions; model fixed across corruption levels',fontsize=10)
    save_figure(fig,root,'G10_robustness' if dataset is None else 'D_'+dataset+'_07_robustness',pd.DataFrame(records))


def cost_structure_stability(root,datasets):
    root=Path(root);main=pd.read_csv(root/'tables/main_dataset_summary.csv');timing=pd.read_csv(root/'tables/serial_timing.csv')
    costs=timing.groupby(['dataset','model']).fit_seconds.mean();rows=[]
    fig,ax=plt.subplots(figsize=(10.2,5.7),layout='constrained')
    for m,color in zip(ALGORITHMS,COLORS):
        scores=main[main.model==m].set_index('dataset').loc[datasets,'f1_macro_mean'];seconds=costs.xs(m,level='model').reindex(datasets)
        ax.scatter(seconds,scores,label=m,color=color,s=30,alpha=.75)
        rows.extend(dict(dataset=d,model=m,training_seconds=float(seconds[d]),macro_f1=float(scores[d])) for d in datasets)
    ax.set_xscale('log');ax.set_xlabel('Serial training time (s)');ax.set_ylabel('Macro-F1');ax.legend(fontsize=8)
    ax.set_title('Predictive performance and measured training cost | one point per dataset and method')
    save_figure(fig,root,'G11_performance_cost',pd.DataFrame(rows))
    data=pd.read_csv(root/'tables/data_structure_descriptive.csv').set_index('dataset').loc[datasets]
    ranks=pd.read_csv(root/'tables/ranks_f1_macro.csv').set_index('dataset').loc[datasets,'ASCC'];data['ASCC_rank']=ranks
    fig,ax=plt.subplots(figsize=(10,6.3),layout='constrained')
    image=ax.scatter(data.paper_overlap,data.five_neighbor_label_mismatch,c=data.ASCC_rank,cmap='viridis_r',vmin=1,vmax=6,s=65)
    for d,r in data.iterrows():ax.annotate(d,(r.paper_overlap,r.five_neighbor_label_mismatch),xytext=(4,4),textcoords='offset points',fontsize=7)
    ax.set_xlabel('Class overlap proxy: 1 - largest class proportion');ax.set_ylabel('Five-neighbor label mismatch')
    ax.set_title('Descriptive full-data map | never used in fitting or tuning');fig.colorbar(image,ax=ax,label='ASCC Macro-F1 rank among six trees')
    save_figure(fig,root,'G12_local_structure',data.reset_index())
    stability=pd.read_csv(root/'tables/feature_stability_summary.csv');models=[*ALGORITHMS,'node_local','fixed_conductance']
    values=stability.pivot(index='dataset',columns='model',values='jaccard_mean').reindex(index=datasets,columns=models)
    fig,ax=plt.subplots(figsize=(11.8,7.4),layout='constrained');image=ax.imshow(np.ma.masked_invalid(values),aspect='auto',vmin=0,vmax=1,cmap='YlGnBu')
    ax.set_yticks(range(15),datasets);ax.set_xticks(range(8),models,rotation=40,ha='right',fontsize=8)
    for i in range(15):
        for j in range(8):
            v=values.iloc[i,j];ax.text(j,i,'N/A' if pd.isna(v) else f'{v:.2f}',ha='center',va='center',fontsize=7,color='white' if v>.7 else '#22313b')
    fig.colorbar(image,ax=ax,label='Mean pairwise Jaccard');ax.set_title('Actual split-feature stability across fitted outer trees\nEmpty/empty pairs excluded; N/A means no comparable pairs; descriptive dependent pairs')
    save_figure(fig,root,'G14_feature_stability',stability)


def ascc_mechanisms(root,datasets):
    root=Path(root);audit=pd.read_csv(root/'tables/ascc_mechanism_quantities.csv')
    required=['audit_max_conservation_residual','audit_max_node_conservation_residual','audit_max_global_conservation_residual']
    if len(audit)!=225 or audit[required].isna().any().any():raise ValueError('Incomplete current-conservation measurements')
    fig,axes=plt.subplots(1,2,figsize=(12.5,6),layout='constrained');rows=[]
    for key,color in zip(required,COLORS):
        values=audit[key].to_numpy();axes[0].scatter(range(225),np.maximum(values,1e-18),s=9,alpha=.65,color=color,label=key.replace('audit_max_',''))
        rows.extend(dict(dataset='all_outer_fits',quantity=key,fit_index=i,value=float(v),display_floor=1e-18) for i,v in enumerate(values))
    axes[0].axhline(1e-10,color='#444',ls='--');axes[0].set_yscale('log');axes[0].legend(fontsize=6)
    axes[0].set_xlabel('Outer fit index');axes[0].set_ylabel('Absolute current residual');axes[0].set_title('Exact zeros displayed at 1e-18')
    cols=['audit_hard_threshold_evaluations','audit_soft_threshold_evaluations']
    count=audit.groupby('dataset')[cols].mean().reindex(datasets)
    for j,col in enumerate(cols):axes[1].barh(np.arange(15)+(j-.5)*.36,count[col],height=.36,color=COLORS[j],label='Hard screen' if j==0 else 'Soft search')
    axes[1].set_yticks(range(15),datasets,fontsize=7);axes[1].set_xscale('log');axes[1].legend(fontsize=8,loc='lower center',bbox_to_anchor=(.5,1.01),ncol=2,frameon=False);axes[1].set_xlabel('Threshold evaluations')
    rows.extend(dict(dataset=dataset,quantity=key,fit_index=-1,value=float(value),display_floor=0.)
                for dataset,row in count.iterrows() for key,value in row.items())
    save_figure(fig,root,'G17_conservation_search',pd.DataFrame(rows))
    fold=pd.read_csv(root/'tables/main_fold_results.csv');ascc=fold[fold.model=='ASCC'].merge(audit,on=['dataset','model','repeat','fold'],validate='one_to_one')
    summary=ascc.groupby('dataset').agg(before=('audit_nodes_before_pruning','mean'),after=('nodes','mean'),root_leaf_fraction=('nodes',lambda x:float(np.mean(x==1)))).reindex(datasets)
    summary.reset_index().to_csv(root/'tables/ascc_pruning_boundary.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(12.5,6.2),layout='constrained')
    for j,col in enumerate(['before','after']):axes[0].barh(np.arange(15)+(j-.5)*.36,summary[col],height=.36,color=COLORS[j],label=col+' pruning')
    axes[0].set_yticks(range(15),datasets,fontsize=7);axes[0].legend(fontsize=8);axes[0].set_xlabel('Mean node count')
    axes[1].barh(range(15),summary.root_leaf_fraction,color=COLORS[0]);axes[1].set_yticks(range(15),datasets,fontsize=7)
    axes[1].set_xlim(0,1);axes[1].set_xlabel('Fraction ending as a root leaf');fig.suptitle('ASCC pruning and small-sample behavior')
    save_figure(fig,root,'G18_pruning_boundary',summary.reset_index())
    control=pd.read_csv(root/'tables/pruning_control_2x2_summary.csv');conditions=['soft_pruned','hard_pruned','soft_unpruned','hard_unpruned']
    fig,axes=plt.subplots(1,2,figsize=(11.4,5),layout='constrained');out=[]
    for ax,key in zip(axes,['f1_macro','root_leaf_fraction']):
        group=control.groupby('condition')[key];mean=group.mean().reindex(conditions);error=group.std(ddof=1).reindex(conditions)/np.sqrt(15)
        ax.bar(range(4),mean,yerr=error,capsize=3,color=COLORS[:4]);ax.set_xticks(range(4),conditions,rotation=30,ha='right',fontsize=8)
        complete_bar_limits(ax,mean.to_numpy(),error.to_numpy());ax.set_ylabel('Macro-F1' if key=='f1_macro' else 'Root-leaf fraction')
        out.extend(dict(condition=c,quantity=key,value=float(mean[c]),error=float(error[c]),error_type='SEM across 15 dataset means') for c in conditions)
    fig.suptitle('Exploratory routing x pruning control | identical growth samples')
    save_figure(fig,root,'G19_same_growth_control',pd.DataFrame(out))
    x=np.linspace(-2,2,401);fraction=np.linspace(0,1,201);fig,axes=plt.subplots(1,2,figsize=(11.4,4.8),layout='constrained');out=[]
    for beta in [1,2,5,10,20]:
        q=1/(1+np.exp(beta*x));axes[0].plot(x,q,label='beta='+str(beta));out.extend(dict(quantity='qL_beta_'+str(beta),x=float(a),value=float(b)) for a,b in zip(x,q))
    axes[0].set_xlabel('Standardized value minus threshold');axes[0].set_ylabel('Left-routing probability');axes[0].legend(fontsize=7)
    energy=fraction**2+(1-fraction)**2;balance=(2*fraction-1)**2
    axes[1].plot(fraction,energy,label='E');axes[1].plot(fraction,(1+balance)/2,'--',label='(1+B)/2');axes[1].plot(fraction,balance,':',label='B')
    axes[1].set_xlabel('Left-current fraction');axes[1].set_ylabel('Dimensionless proxy');axes[1].legend()
    out.extend(dict(quantity=quantity,x=float(a),value=float(value)) for a,e,b in zip(fraction,energy,balance)
               for quantity,value in [('E',e),('B',b),('(1+B)/2',(1+b)/2)])
    fig.suptitle('Analytical mechanism illustration | equal fixed branch conductances\nNot measured hardware energy')
    save_figure(fig,root,'G16_routing_energy_identity',pd.DataFrame(out))


def workflow(root):
    from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
    fig,axes=plt.subplots(2,1,figsize=(13.4,8.5));fig.subplots_adjust(left=.04,right=.98,bottom=.06,top=.91,hspace=.35)
    rows=[]
    definitions=[('Common evaluation',[
        'Locked outer split\nOuter test excluded',
        'Inner 3-fold selection\n4 configurations per method',
        'Selected pipeline refit\n6 single-tree methods',
        'Locked outer test\nSave sample probabilities']),
        ('ASCC selected fit',[
        'Growth / prune holdout\nTraining-only transforms',
        'All-feature hard screen\nInherited conductances',
        'Top-K soft split search\nGain, energy and complexity',
        'Conserving recursion\nqR = 1 - qL',
        'Validation pruning\nHoldout labels only',
        'Leaf-mixture prediction\nConserved sample current'])]
    for panel,(title,labels) in enumerate(definitions):
        ax=axes[panel];ax.axis('off');ax.set_xlim(-.2,12.05);ax.set_ylim(0,4.3)
        ax.set_title(title,loc='left',fontsize=12,fontweight='bold',pad=9)
        positions=([(i*3.05,1.5) for i in range(4)] if panel==0 else
                   [(0,2.5),(4.15,2.5),(8.3,2.5),(8.3,.2),(4.15,.2),(0,.2)])
        width=2.65 if panel==0 else 3.2;height=1.3
        for i,(text,(x,y)) in enumerate(zip(labels,positions)):
            ax.add_patch(FancyBboxPatch((x,y),width,height,boxstyle='round,pad=.08',linewidth=.8,
                                       edgecolor='#6d8090',facecolor='#f1e5e6' if panel else '#e8eff4'))
            ax.text(x+width/2,y+height/2,text,ha='center',va='center',fontsize=8.5)
            rows.append(dict(panel=title,step=i+1,description=text.replace('\n','; ')))
        for (x,y),(u,v) in zip(positions[:-1],positions[1:]):
            if u>x:start=(x+width+.08,y+height/2);end=(u-.08,v+height/2)
            elif u<x:start=(x-.08,y+height/2);end=(u+width+.08,v+height/2)
            else:start=(x+width/2,y-.08);end=(u+width/2,v+height+.08)
            ax.add_patch(FancyArrowPatch(start,end,arrowstyle='-|>',mutation_scale=12,linewidth=.9,color='#607789'))
    fig.suptitle('Study and ASCC algorithm workflow\nAll model selection, transforms and pruning remain inside outer training',fontsize=12)
    save_figure(fig,root,'G15_experiment_framework',pd.DataFrame(rows))
