"""Render the complete measured figure cohort; rerenders are not new experiments."""
from pathlib import Path
import json
import pandas as pd
from audit_execution import audit
from audit_robustness import audit as audit_robustness
import render_updated_figures as r
import render_ablation_and_time as a
import classification_diagnostics as d
import tree_complexity as c
import extended_figures as e


def build(root):
    root=Path(root);audit(root,require_complete=True);audit_robustness(root,complete=True)
    inventory=json.loads((root/'results/data_inventory.json').read_text());datasets=[m['dataset'] for m in inventory]
    main=pd.read_csv(root/'tables/main_oof_repeat_results.csv');sens=pd.read_csv(root/'tables/sensitivity_all_points.csv')
    ablation=pd.read_csv(root/'tables/ablation_oof_repeat_results.csv');timing=pd.read_csv(root/'tables/serial_timing.csv')
    folds=pd.read_csv(root/'tables/main_fold_results.csv')
    r.performance(main,datasets,root);r.joint(sens,root);r.single_factor(sens,root)
    r.joint_surface_and_contours(sens,root)
    a.ablation(main,ablation,datasets,root);a.timing(timing,datasets,root);a.make_timing_tables(timing,datasets,root)
    c.render(folds,datasets,root);d.render_calibration(root,inventory)
    e.macro_panels(root,datasets);e.statistics(root);e.robustness(root,datasets)
    e.cost_structure_stability(root,datasets);e.ascc_mechanisms(root,datasets);e.workflow(root)
    for meta in inventory:
        name=meta['dataset'];r.performance(main,datasets,root,name);r.joint(sens,root,name);r.single_factor(sens,root,name)
        a.ablation(main,ablation,datasets,root,name);a.timing(timing,datasets,root,name)
        c.render(folds,datasets,root,name);d.render_dataset(root,meta);e.robustness(root,datasets,name)
        print('COMPLETE_DATASET_FIGURES',name,flush=True)
    # A four-factor study additionally shows the measured energy/depth slices.
    energy_factor(sens,root)
    return sorted((root/'figures').glob('*.png'))


def energy_factor(frame,root):
    import numpy as np
    from render_updated_figures import plt,save_figure,COLORS,complete_bar_limits
    fig,axes=plt.subplots(1,2,figsize=(11.8,4.9),layout='constrained');rows=[]
    base=frame[frame.kind=='energy_depth']
    for ax,label,subset,key in [(axes[0],'Energy coefficient (depth=3)',base[base.second==3],'first'),
                                (axes[1],'Maximum depth (energy=.01)',base[base['first']==.01],'second')]:
        for metric,color,fmt in [('accuracy',COLORS[0],'o-'),('f1_macro',COLORS[1],'s--')]:
            per_data=subset.groupby(['dataset',key])[metric].mean().unstack(0)
            mean=per_data.mean(axis=1);error=per_data.std(axis=1,ddof=1)/np.sqrt(15)
            ax.errorbar(mean.index,mean,yerr=error,fmt=fmt,color=color,capsize=3,label='Accuracy' if metric=='accuracy' else 'Macro-F1')
            rows.extend(dict(parameter=label,metric=metric,level=l,value=float(v),error=float(e),error_type='SEM across fifteen dataset means') for l,v,e in zip(mean.index,mean,error))
        ax.set_xlabel(label);ax.legend(fontsize=8);ax.grid(alpha=.15)
        if key=='first':ax.set_xscale('symlog',linthresh=.001)
        ax.set_xticks(sorted(subset[key].unique()),[f'{x:g}' for x in sorted(subset[key].unique())])
        selected=[row for row in rows if row['parameter']==label]
        complete_bar_limits(ax,np.array([v['value'] for v in selected]),np.array([v['error'] for v in selected]));ax.set_ylabel('Validation score')
    fig.suptitle('Measured one-factor slices | fixed K=16, beta=5, minimum equivalent leaf samples=2, no pruning\nTraining-only validation; energy axis uses symlog with linear region around zero',fontsize=10)
    save_figure(fig,root,'G08b_energy_depth_factors',pd.DataFrame(rows))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path);build(parser.parse_args().root)
