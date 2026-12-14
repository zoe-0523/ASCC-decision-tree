"""Strict six-algorithm table builder. Missing results stop generation.

Input is one actual complete execution: dataset, model, repeat and the six
metric columns, one complete OOF result per dataset/model/repetition.
This module does not fill gaps, copy literature values, or pool executions.
"""
from pathlib import Path
import json
from statistics import fmean,stdev
import numpy as np
import pandas as pd
from six_metrics import METRICS
from study_contract import ALGORITHMS

MODELS=ALGORITHMS
TITLES=('Accuracy','Precision macro','Recall macro','F1-score macro','Specificity macro','Sensitivity macro')


def validate_results(frame, datasets):
    required={'dataset','model','repeat',*METRICS}
    if not required.issubset(frame.columns):
        raise ValueError('Missing required result fields: '+str(sorted(required-set(frame.columns))))
    if len(datasets)!=15 or len(set(datasets))!=15:
        raise ValueError('Exactly the 15 actual dataset identifiers are required')
    keys=['dataset','model','repeat']
    if frame[keys].isna().any().any() or frame.duplicated(keys).any():
        raise ValueError('Missing or duplicate dataset/model/repetition keys')
    actual=set(frame[keys].itertuples(index=False,name=None))
    expected={(dataset,model,repeat) for dataset in datasets for model in MODELS for repeat in range(3)}
    if actual!=expected:
        raise ValueError(f'Incomplete six-algorithm execution: missing={len(expected-actual)}, unexpected={len(actual-expected)}')
    values=frame[list(METRICS)].to_numpy(dtype=float)
    if not np.isfinite(values).all() or np.any(values<0) or np.any(values>1):
        raise ValueError('Metrics must be finite values between 0 and 1')
    if not np.array_equal(frame['recall_macro'].to_numpy(),frame['sensitivity_macro'].to_numpy()):
        raise ValueError('Recall and sensitivity must agree for the same macro definition')
    return frame


def best_and_second(values):
    values=np.asarray(values,dtype=float)
    if values.shape!=(len(MODELS),) or not np.isfinite(values).all():raise ValueError(f'{len(MODELS)} finite means required')
    best=np.isclose(values,values.max(),atol=1e-12,rtol=0)
    second=np.zeros(len(MODELS),dtype=bool)
    if not best.all():second=(~best)&np.isclose(values,values[~best].max(),atol=1e-12,rtol=0)
    return best,second


def dataset_equal_seed_means(frame,metric):
    """One equal-dataset average per model and statistical seed, never per rerun."""
    rows=[]
    for model in MODELS:
        for repeat in range(3):
            group=frame[(frame.model==model)&(frame.repeat==repeat)]
            if len(group)!=15 or group.dataset.nunique()!=15:
                raise ValueError('Fifteen unique dataset results per model and seed are required')
            rows.append(dict(metric=metric,model=model,repeat=repeat,
                             mean_over_datasets=fmean(group[metric].tolist())))
    return pd.DataFrame(rows)


def build_tables(csv_path, inventory_path, output_directory):
    frame=pd.read_csv(csv_path)
    inventory=json.loads(Path(inventory_path).read_text(encoding='utf-8'))
    datasets=[row['dataset'] for row in inventory]
    validate_results(frame,datasets)  # Stop before creating output files if any result is absent.
    frame=frame.sort_values(['dataset','model','repeat'],kind='stable').reset_index(drop=True)
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER
    from reportlab.lib.pagesizes import A4,landscape
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.cidfonts import UnicodeCIDFont
    from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,PageBreak
    pdfmetrics.registerFont(UnicodeCIDFont('STSong-Light'))
    text=ParagraphStyle('text',fontName='STSong-Light',fontSize=9,leading=12)
    heading=ParagraphStyle('heading',parent=text,fontSize=14,leading=19)
    cell=ParagraphStyle('cell',fontName='Helvetica',fontSize=8.5,leading=11,alignment=TA_CENTER)
    header=ParagraphStyle('header',parent=text,alignment=TA_CENTER)
    def para(value,style=cell):return Paragraph(str(value),style)
    def format_value(value,first,second):
        return para('<b>'+value+'</b>' if first else '<u>'+value+'</u>' if second else value)
    summary=frame.groupby(['dataset','model'])[list(METRICS)].agg(['mean','std'])
    assert len(summary)==len(datasets)*len(MODELS)
    output=Path(output_directory);output.mkdir(parents=True,exist_ok=True)
    flat=summary.copy();flat.columns=['_'.join(k) for k in flat.columns]
    flat.reset_index().to_csv(output/'requested_models_six_metrics_summary.csv',index=False)
    story=[];numeric=[];average_numeric=[];average_seeds=[]
    for table_number,(metric,title) in enumerate(zip(METRICS,TITLES),1):
        if table_number>1:story.append(PageBreak())
        story.extend([para(f'表{table_number} 六种算法的{title}对比（均值±标准差）',heading),
                      para('每数据集3次完整折外预测指标的均值±样本标准差；分值0至1。粗体为最优，划线为次优，按未四舍五入的均值确定并列。',text),
                      para('平均行先对每个原随机种子的15数据集指标等权平均，再对3个种子均值计算均值±样本标准差。它不混合软件执行，也不平均各数据集的标准差。',text),
                      para('Precision、Recall、F1、Specificity与Sensitivity均为逐类一对其余类计算后的宏平均；Recall与Sensitivity同义。二分类时宏平均Specificity也等于宏平均Recall。',text),
                      para('EWDT为高维复现：奇异值经右奇异向量载荷平方回映至原始特征，以特征权重乘信息增益率评分；该对应关系为本研究事先固定的实现约定。',text),
                      Spacer(1,8)])
        rows=[[para('数据集',header)]+[para(m,header) for m in MODELS]]
        matrix=[];csv_rows=[]
        for number,dataset in enumerate(datasets,1):
            means=np.array([summary.loc[(dataset,m),(metric,'mean')] for m in MODELS])
            sds=np.array([summary.loc[(dataset,m),(metric,'std')] for m in MODELS])
            assert np.isfinite(sds).all()
            first,second=best_and_second(means);matrix.append(means)
            rows.append([para(f'D{number:02} {dataset}')]+[format_value(f'{means[i]:.3f} ± {sds[i]:.3f}',first[i],second[i]) for i in range(len(MODELS))])
            record={'dataset_id':f'D{number:02}','dataset':dataset}
            for i,model in enumerate(MODELS):
                record[model]=f'{means[i]:.3f} ± {sds[i]:.3f}'
                numeric.append(dict(metric=metric,dataset=dataset,model=model,mean=means[i],std=sds[i],is_best=bool(first[i]),is_second=bool(second[i])))
            csv_rows.append(record)
        seed_means=dataset_equal_seed_means(frame,metric);average_seeds.extend(seed_means.to_dict('records'))
        triples=[seed_means[seed_means.model==model].mean_over_datasets.tolist() for model in MODELS]
        average=np.array([fmean(values) for values in triples]);average_sd=np.array([stdev(values) for values in triples])
        np.testing.assert_allclose(average,np.array(matrix).mean(axis=0),rtol=0,atol=1e-14,
                                   err_msg='Adding a defined SD must not change the equal-dataset mean')
        first,second=best_and_second(average)
        average_values=[f'{average[i]:.3f} ± {average_sd[i]:.3f}' for i in range(len(MODELS))]
        rows.append([para('平均',header)]+[format_value(average_values[i],first[i],second[i]) for i in range(len(MODELS))])
        csv_rows.append({'dataset_id':'平均','dataset':'15数据集等权',**{m:average_values[i] for i,m in enumerate(MODELS)}})
        average_numeric.extend(dict(metric=metric,model=model,mean=average[i],std=average_sd[i],
                                    statistical_repeats=3,datasets=15,ddof=1,
                                    is_best=bool(first[i]),is_second=bool(second[i])) for i,model in enumerate(MODELS))
        pd.DataFrame(csv_rows).to_csv(output/f'table_{table_number:02}_{metric}.csv',index=False)
        table=Table(rows,colWidths=[130]+[82]*len(MODELS),rowHeights=[28]+[23]*(len(datasets)+1),hAlign='CENTER')
        table.setStyle(TableStyle([('VALIGN',(0,0),(-1,-1),'MIDDLE'),('LINEABOVE',(0,0),(-1,0),1,colors.black),
                                  ('LINEBELOW',(0,0),(-1,0),.6,colors.black),('LINEABOVE',(0,-1),(-1,-1),.6,colors.black),
                                  ('LINEBELOW',(0,-1),(-1,-1),1,colors.black),('LEFTPADDING',(0,0),(-1,-1),2),('RIGHTPADDING',(0,0),(-1,-1),2)]))
        story.append(table)
    pd.DataFrame(numeric).to_csv(output/'requested_models_table_cells.csv',index=False)
    pd.DataFrame(average_numeric).to_csv(output/'requested_models_average_summary.csv',index=False)
    pd.DataFrame(average_seeds).to_csv(output/'requested_models_average_seed_results.csv',index=False)
    SimpleDocTemplate(str(output/'ASCC_六算法六指标对比表.pdf'),pagesize=landscape(A4),leftMargin=24,rightMargin=24,topMargin=24,bottomMargin=24).build(story)
    return output/'ASCC_六算法六指标对比表.pdf'
