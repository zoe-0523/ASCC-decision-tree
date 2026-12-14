"""Six-tree confusion, ROC, PR and calibration plots from complete OOF data.

Pooled repetitions are descriptive and dependent. Multiclass curves use micro
one-vs-rest; their areas are not the per-repeat macro AUROC in the main table.
PR trapezoid area and average precision are recorded as distinct quantities.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import (confusion_matrix,roc_curve,precision_recall_curve,
                             auc,average_precision_score,roc_auc_score)
from audit_execution import join_oof,independently_score
from study_contract import ALGORITHMS


def load_repeated_oof(root,meta):
    root=Path(root)
    data=pd.read_csv(root/'data'/meta['file'],header=None)
    classes,y=np.unique(data.iloc[:,-1].astype(str),return_inverse=True)
    result={}
    for model in ALGORITHMS:
        folder='main' if model in {'ASCC','ID3','C4.5'} else 'literature'
        repeated=[]
        for repeat in range(3):
            records=[]
            for fold in range(5):
                path=root/'results'/folder/f"{meta['dataset']}__r{repeat}f{fold}__{model}.json"
                row=json.loads(path.read_text())
                if (row['classes']!=classes.tolist() or row['model']!=model
                    or row['dataset']!=meta['dataset'] or row['execution']!=root.name):
                    raise ValueError('OOF provenance or class-column mismatch')
                records.append(row)
            probability,_=join_oof(records,y,len(classes))
            repeated.append(probability)
        result[model]=np.concatenate(repeated,axis=0)
    return np.tile(y,3),classes,result


def class_display_order(classes):
    """A numeric display permutation never changes the probability convention."""
    try:
        numeric=np.asarray(classes,dtype=float)
        if np.isfinite(numeric).all():return np.argsort(numeric,kind='stable')
    except (ValueError,TypeError):pass
    return np.arange(len(classes))


def diagnostic_values(y,probability,classes):
    y=np.asarray(y);probability=np.asarray(probability,dtype=float);classes=np.asarray(classes)
    independently_score(y,probability)
    if len(classes)!=probability.shape[1] or len(np.unique(classes))!=len(classes):
        raise ValueError('Invalid declared class labels')
    if set(np.unique(y))!=set(range(len(classes))):raise ValueError('OOF curves require all declared classes')
    order=class_display_order(classes)
    counts=confusion_matrix(y,probability.argmax(axis=1),labels=order)
    normalized=counts/counts.sum(axis=1,keepdims=True)
    if len(classes)==2:
        target=(y==1).astype(int);score=probability[:,1]
        positive_label=str(classes[1]);scope='binary positive class '+positive_label
    else:
        target=np.eye(len(classes),dtype=int)[y].ravel();score=probability.ravel()
        positive_label='micro one-vs-rest';scope=positive_label
    fpr,tpr,_=roc_curve(target,score)
    precision,recall,_=precision_recall_curve(target,score)
    confidence=probability.max(axis=1);correct=probability.argmax(axis=1)==y
    bin_index=np.minimum((confidence*10).astype(int),9)
    calibration=[]
    for b in range(10):
        selected=bin_index==b
        if not selected.any():continue # Empty bins are omitted, not zero accuracy.
        calibration.append(dict(bin=b,left=b/10,right=(b+1)/10,count=int(selected.sum()),
                                mean_confidence=float(confidence[selected].mean()),
                                observed_accuracy=float(correct[selected].mean())))
    roc_area=float(auc(fpr,tpr))
    if not np.isclose(roc_area,roc_auc_score(target,score),rtol=0,atol=1e-12):
        raise ValueError('ROC curve area disagrees with independent AUC')
    return dict(counts=counts,normalized=normalized,display_classes=classes[order],
                roc=pd.DataFrame({'false_positive_rate':fpr,'true_positive_rate':tpr}),
                pr=pd.DataFrame({'recall':recall,'precision':precision}),
                calibration=pd.DataFrame(calibration),positive_prevalence=float(target.mean()),
                roc_area=roc_area,pr_trapezoid_area=float(auc(recall,precision)),
                average_precision=float(average_precision_score(target,score)),
                positive_label=positive_label,curve_scope=scope)


def render_dataset(root,meta):
    # Read and validate every requested model before creating any output.
    y,classes,predictions=load_repeated_oof(root,meta)
    values={model:diagnostic_values(y,predictions[model],classes) for model in ALGORITHMS}
    from render_updated_figures import plt,COLORS,save_figure
    name=meta['dataset'];numeric=Path(root)/'tables/plot_data'
    numeric.mkdir(parents=True,exist_ok=True)
    fig,axes=plt.subplots(2,3,figsize=(13.2,7.7),layout='constrained')
    confusion_rows=[];area_rows=[]
    for ax,model in zip(axes.flat,ALGORITHMS):
        current=values[model];cm=current['counts'];norm=current['normalized'];labels=current['display_classes']
        image=ax.imshow(norm,cmap='Blues',vmin=0,vmax=1)
        np.testing.assert_array_equal(np.asarray(image.get_array()),norm)
        ax.set_title(model);ax.set_xticks(range(len(classes)),labels,rotation=45,ha='right',fontsize=7)
        ax.set_yticks(range(len(classes)),labels,fontsize=7);ax.set_xlabel('Predicted');ax.set_ylabel('True')
        for i,true_class in enumerate(labels):
            for j,predicted_class in enumerate(labels):
                ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=8 if len(classes)<6 else 6,
                        color='white' if norm[i,j]>.55 else '#233540')
                confusion_rows.append(dict(dataset=name,model=model,true_class=true_class,
                    predicted_class=predicted_class,count=int(cm[i,j]),row_fraction=float(norm[i,j])))
        area_rows.append(dict(dataset=name,model=model,curve_scope=current['curve_scope'],
            positive_label=current['positive_label'],roc_area=current['roc_area'],
            pr_trapezoid_area=current['pr_trapezoid_area'],average_precision=current['average_precision'],
            observations=len(y),statistical_scope='descriptive; three dependent OOF repetitions pooled'))
    for ax in list(axes.flat)[len(ALGORITHMS):]:ax.set_visible(False)
    fig.suptitle(name+f' | {len(ALGORITHMS)} single trees | pooled three complete OOF repetitions\n'+
        'Each sample appears three times; counts annotated; row-normalized colors',fontsize=11)
    save_figure(fig,root,'D_'+name+'_02_confusion',pd.DataFrame(confusion_rows))
    pd.DataFrame(area_rows).to_csv(numeric/(name+'__curve_areas.csv'),index=False)
    for kind in ['ROC','PR']:
        fig,ax=plt.subplots(figsize=(9.4,6.3),layout='constrained');curve_rows=[]
        for color,model in zip(COLORS,ALGORITHMS):
            current=values[model];curve=current['roc' if kind=='ROC' else 'pr']
            x,ycurve=curve.iloc[:,0].to_numpy(),curve.iloc[:,1].to_numpy()
            area=current['roc_area' if kind=='ROC' else 'pr_trapezoid_area']
            label=f'{model} | '+('AUC' if kind=='ROC' else 'AUPRC (trapezoid)')+f'={area:.3f}'
            line,=ax.plot(x,ycurve,color=color,label=label)
            np.testing.assert_array_equal(line.get_xdata(),x);np.testing.assert_array_equal(line.get_ydata(),ycurve)
            curve_rows.extend(dict(model=model,x=float(a),y=float(b)) for a,b in zip(x,ycurve))
        if kind=='ROC':
            ax.plot([0,1],[0,1],':',color='#777777');ax.set_xlabel('False positive rate');ax.set_ylabel('True positive rate')
        else:
            ax.axhline(values['ASCC']['positive_prevalence'],ls=':',color='#777777',label='Positive prevalence')
            ax.set_xlabel('Recall');ax.set_ylabel('Precision')
        ax.set_xlim(0,1);ax.set_ylim(0,1.02);ax.legend(fontsize=8)
        ax.set_title(name+' | '+kind+' | '+values['ASCC']['curve_scope']+'\n'+
            'Three dependent OOF repeats pooled; descriptive curve')
        save_figure(fig,root,'D_'+name+('_03_ROC' if kind=='ROC' else '_04_PR'),pd.DataFrame(curve_rows))
    return values


def render_calibration(root,inventory):
    # Pool observations across datasets explicitly; this is sample-weighted,
    # distinct from the equal-dataset aggregate used for comparison bars.
    counts={m:[] for m in ALGORITHMS}
    for meta in inventory:
        y,classes,predictions=load_repeated_oof(root,meta)
        for model in ALGORITHMS:
            part=diagnostic_values(y,predictions[model],classes)['calibration'].copy()
            part['dataset']=meta['dataset'];counts[model].append(part)
    from render_updated_figures import plt,COLORS,save_figure
    fig,ax=plt.subplots(figsize=(8.7,6.2),layout='constrained');rows=[]
    for color,model in zip(COLORS,ALGORITHMS):
        frame=pd.concat(counts[model],ignore_index=True);aggregate=[]
        for b,group in frame.groupby('bin',sort=True):
            n=group['count'].to_numpy()
            entry=dict(model=model,bin=int(b),count=int(n.sum()),
                mean_confidence=float(np.average(group.mean_confidence,weights=n)),
                observed_accuracy=float(np.average(group.observed_accuracy,weights=n)))
            aggregate.append(entry);rows.append(entry)
        ax.plot([r['mean_confidence'] for r in aggregate],[r['observed_accuracy'] for r in aggregate],
                'o-',markersize=4,color=color,label=model)
    ax.plot([0,1],[0,1],':',color='#777777');ax.set(xlim=(0,1),ylim=(0,1),
        xlabel='Mean maximum predicted probability',ylabel='Observed classification accuracy',
        title='Confidence calibration | six single trees\nSample-weighted pooled OOF predictions; descriptive')
    ax.legend(fontsize=8);save_figure(fig,root,'G13_calibration',pd.DataFrame(rows))
