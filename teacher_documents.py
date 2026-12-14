"""Advisor-facing conclusions, methods and reference-style data tables.

Numerical statements are derived from the complete current prediction cohort.
Literature supplies methods and layout only, never measured result values.
"""
from pathlib import Path
import html,json
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4,landscape
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,PageBreak
from audit_execution import audit
from render_ablation_and_time import validate_timing
from comparison_tables import best_and_second
from study_contract import ALGORITHMS,METRICS,ABLATIONS,EXECUTIONS

pdfmetrics.registerFont(UnicodeCIDFont('STSong-Light'))
BODY=ParagraphStyle('body',fontName='STSong-Light',fontSize=10.5,leading=16,spaceAfter=7,wordWrap='CJK')
TITLE=ParagraphStyle('title',parent=BODY,fontSize=18,leading=26,spaceAfter=14,textColor=colors.black)
HEADING=ParagraphStyle('heading',parent=BODY,fontSize=13,leading=20,spaceBefore=8,spaceAfter=7,textColor=colors.black,keepWithNext=True)
CELL=ParagraphStyle('cell',parent=BODY,fontSize=8.6,leading=12,spaceAfter=0,alignment=1)
NUMBER=ParagraphStyle('number',parent=CELL,fontName='Helvetica')
SMALL=ParagraphStyle('small',parent=BODY,fontSize=9,leading=13)


def p(text,style=BODY):return Paragraph(html.escape(str(text)),style)
def v(x):return f'{float(x):.3f}'
def sec(x):return f'{float(x):.4g}'


def timing_variability(timing):
    rows=[]
    for (dataset,model),group in timing.groupby(['dataset','model']):
        for quantity in ['fit_seconds','predict_seconds']:
            values=group[quantity].to_numpy();mean=float(values.mean());sd=float(values.std(ddof=1))
            rows.append(dict(dataset=dataset,model=model,quantity=quantity,trials=len(values),
                mean_seconds=mean,sample_sd_seconds=sd,high_relative_variation=bool(sd>mean)))
    return pd.DataFrame(rows)


def timing_variation_note(timing):
    marked=timing_variability(timing);marked=marked[marked.high_relative_variation]
    if marked.empty:return '三次计时的波动见样本标准差；不据此替代分类泛化不确定性。'
    return (f'有{len(marked)}个数据集与算法的计时组合，其三次实测的样本标准差超过均值；时间表以*单独标注。'
        '保留全部试次，不选择性删除较慢记录；这些组合仅作描述性比较，不能据此声称稳定的速度优势。')


def timing_source_note(timing):
    if timing.execution.nunique()!=1:raise ValueError('Do not pool dedicated timing sessions')
    return (f'本主时间表来自实际{timing.execution.iloc[0]}的一次完整专用串行会话。'
            '其他软件执行的已有计时原始记录分别保留，不将不同会话拼接或合并成更大计时样本。')


def table(rows,widths=None,header=True,padding=5):
    converted=[[x if isinstance(x,Paragraph) else p(x,CELL) for x in row] for row in rows]
    result=Table(converted,colWidths=widths,repeatRows=1 if header else 0,hAlign='CENTER')
    result.setStyle(TableStyle([('VALIGN',(0,0),(-1,-1),'MIDDLE'),('LEFTPADDING',(0,0),(-1,-1),5),
        ('RIGHTPADDING',(0,0),(-1,-1),5),('TOPPADDING',(0,0),(-1,-1),padding),('BOTTOMPADDING',(0,0),(-1,-1),padding),
        ('LINEABOVE',(0,0),(-1,0),.9,colors.black),('LINEBELOW',(0,0),(-1,0),.5,colors.black),
        ('LINEBELOW',(0,-1),(-1,-1),.9,colors.black)]))
    return result


def write_pdf(path,story,wide=False):
    SimpleDocTemplate(str(path),pagesize=landscape(A4) if wide else A4,leftMargin=32,rightMargin=32,
        topMargin=30,bottomMargin=30,title=path.stem,author='ASCC研究').build(story)


def context(root):
    root=Path(root);audit(root,require_complete=True)
    inventory=json.loads((root/'results/data_inventory.json').read_text());datasets=[r['dataset'] for r in inventory]
    main=pd.read_csv(root/'tables/main_oof_repeat_results.csv')
    means=main.groupby(['dataset','model'])[list(METRICS)].mean().reindex(pd.MultiIndex.from_product([datasets,ALGORITHMS],names=['dataset','model']))
    summary=means.groupby('model').mean().reindex(ALGORITHMS)
    timing=pd.read_csv(root/'tables/serial_timing.csv');validate_timing(timing,datasets)
    pairs=pd.read_csv(root/'tables/paired_statistical_tests.csv');primary=pairs[pairs.metric=='f1_macro'].set_index('baseline')
    return root,inventory,datasets,main,means,summary,timing,primary


def research_question_notes(root):
    evidence=Path(root)/'tables/research_question_evidence_scope.csv'
    if not evidence.exists():return []
    scope=pd.read_csv(evidence)
    if set(scope.question)!={'RQ1/H1','RQ2/H2','RQ3/H3','RQ4/H4'} or len(scope)!=4:
        raise ValueError('Incomplete research-question evidence scope')
    return [p('研究问题与证据边界',HEADING),
        p('RQ1/H1：完整记录全部属性预筛及精细软阈值搜索次数，正式六算法开销使用专用串行计时。现有固定电导消融同时取消候选筛选；尚无这一配对消融的专用串行成本，也没有原始预先定义的性能等价界值，因此不能认定已经证实电导竞争带来等性能降成本。',SMALL),
        p('RQ2/H2：新增事后描述分析固定使用ASCC折外概率前两类之差不超过0.2的共同样本子集，四个同生长路由与剪枝条件使用完全相同的样本。选择规则不读取测试标签、不搜索其他阈值；该概率不确定性只是边界代理，不能冒充真实几何边界。ECE为10个等宽置信分箱，Brier对全部类别平方误差求和后按样本平均；空子集记N/A。扰动实验尚无配对硬路由条件，且软硬路由均可守恒，不能将这些描述证据写成守恒性的单独因果证明。',SMALL),
        p('RQ3/H3：结合no_energy消融、实测能量×深度网格和结构审计解释性能与复杂度变化。固定相等支路下E=(1+B)/2，能量代理与平衡项代数相关；没有独立物理能耗或硬件节能证据，不将该假设统一标为通过。',SMALL),
        p('RQ4/H4：新增稳定性表只在每个种子的5个外折内形成10对相关树，再单列三种子的描述均值与样本标准差。Kuncheva仅用于同一原始特征宇宙中等大小、非空且非全集的特征集合；其余写明N/A。原记录未保存幸存电导的完整数值，无法排除内部均匀权重退化，故有效电导稳定性暂记N/A，不能由Top特征下标或根叶全1回退推成完美稳定。也不把105对相关树当独立样本计算置信区间。',SMALL),
        p('新增分析属于原实验之后固定规则的描述性核查，不参与原模型选参或改进候选选择。逐样本子集、各条件指标、特征配对及证据缺口见rq2_*、rq4_*、rq1_rq3_search_and_energy_audit.csv与research_question_evidence_scope.csv。',SMALL)]


def conclusions(root):
    root,inventory,datasets,main,means,summary,timing,primary=context(root)
    out=root/'reports';out.mkdir(exist_ok=True)
    rank=pd.read_csv(root/'tables/ranks_f1_macro.csv').set_index('dataset').loc['平均排名']
    winner=summary.f1_macro.idxmax();ascc=summary.loc['ASCC'];bydata=means.f1_macro.unstack().reindex(index=datasets,columns=ALGORITHMS)
    ties=np.isclose(bydata.ASCC.to_numpy(),bydata.max(axis=1).to_numpy(),atol=1e-12,rtol=0)
    statements=[f'本研究在原15个完整高维数据集上比较ASCC、EWDT、AHDT、CCFDT、ID3和C4.5六种单决策树。以宏平均F1为主要指标，按数据集等权汇总，ASCC的Accuracy为{ascc.accuracy:.3f}，Macro-F1为{ascc.f1_macro:.3f}，平均排名为{rank["ASCC"]:.3f}。',
        f'六种方法中，{winner}的平均Macro-F1最高，为{summary.loc[winner,"f1_macro"]:.3f}。ASCC在{int(ties.sum())}/15个数据集上达到最优或并列最优；各数据集表现见六指标对比表，不能由整体均值推断每个数据集均占优。']
    significant=[m for m in ALGORITHMS[1:] if primary.loc[m,'p_holm']<=.05 and primary.loc[m,'mean_difference']>0]
    negative=[m for m in ALGORITHMS[1:] if primary.loc[m,'p_holm']<=.05 and primary.loc[m,'mean_difference']<0]
    statements.append('主要统计比较以15个数据集为配对单位，对ASCC与其余五种方法的Macro-F1差值进行精确符号枚举Wilcoxon检验并作Holm校正。'+
        ('ASCC显著高于'+ '、'.join(significant)+'。' if significant else '没有得到ASCC显著高于其他方法的校正后证据。')+
        ('ASCC显著低于'+'、'.join(negative)+'。' if negative else '')+'其余比较不能表述为已证实的优势。')
    statements.append('ASCC、ID3与C4.5在相同划分下的逐样本预测和选参已与上次工程对应结果核对一致。本轮Holm校正针对五个预定单树对照；比较集合的变化可影响校正p值和相对排名，不能解释为ASCC分类分数提高。')
    story=[p('ASCC单决策树对比实验结论',TITLE),*[p(s) for s in statements],p('主要指标与训练开销',HEADING)]
    time=timing.groupby(['dataset','model'])[['fit_seconds','predict_seconds']].mean().groupby('model').mean().reindex(ALGORITHMS)
    story.append(table([['算法','Accuracy','Macro-F1','平均排名','训练 秒','预测 秒']]+
        [[m,v(summary.loc[m,'accuracy']),v(summary.loc[m,'f1_macro']),v(rank[m]),sec(time.loc[m,'fit_seconds']),sec(time.loc[m,'predict_seconds'])] for m in ALGORITHMS],
        [76,76,76,76,108,108]))
    story.extend([p('时间取一个固定外层划分上的三次独立重新拟合，串行执行、预热运行库并轮换方法顺序。训练包含预处理，不含调参；预测为该测试批次总时间。此处为15个数据集时间均值的等权平均。',SMALL),p(timing_source_note(timing),SMALL),p(timing_variation_note(timing),SMALL),PageBreak(),p('参数与消融结果',HEADING)])
    statements.append(timing_variation_note(timing))
    sensitivity=pd.read_csv(root/'tables/sensitivity_all_points.csv')
    for kind,label in [('K_beta','K与beta'),('energy_depth','能量系数与最大深度')]:
        average=sensitivity[sensitivity.kind==kind].groupby(['dataset','first','second']).f1_macro.mean().groupby(['first','second']).mean()
        low,high=average.min(),average.max();best=[f'({a:g}, {b:g})' for a,b in average.index[np.isclose(average,high,rtol=0,atol=1e-12)]]
        text=f'{label}联合网格的等权平均验证Macro-F1范围为{low:.3f}至{high:.3f}；最优或并列最优坐标为'+ '、'.join(best)+'。这些是外层训练集内部的验证结果，不是测试集性能，也未回填为主实验的统一最优参数。'
        statements.append(text);story.append(p(text))
    ab=pd.read_csv(root/'tables/ablation_oof_repeat_results.csv');abmean=ab.groupby(['dataset','model']).f1_macro.mean().groupby('model').mean()
    abr=pd.read_csv(root/'tables/ablation_paired_tests.csv');abr=abr[abr.metric=='f1_macro'].set_index('variant')
    story.append(table([['消融条件','Macro-F1','完整模型减消融','Holm p']]+
        [[name,v(abmean[name]),f'{ascc.f1_macro-abmean[name]:+.3f}',f'{abr.loc[name,"p_holm"]:.4g}'] for name in ABLATIONS],[178,100,142,100]))
    story.append(p('消融继承同折完整模型的已选参数。fixed_conductance同时取消候选筛选；no_pruning使用较大的生长训练集，因此这两项不是严格单一因素消融。补充的同生长样本软硬路由与剪枝2×2控制用于分离这些影响。',SMALL))
    boundary=pd.read_csv(root/'tables/ascc_pruning_boundary.csv');root_rate=float(boundary.root_leaf_fraction.mean())
    text=f'ASCC外层树退化为根叶的比例按数据集等权平均为{root_rate:.3f}。该现象应结合剪枝前后节点数、验证样本规模和同生长样本控制解释，不能仅凭总均值判断机制有效。'
    statements.append(text);story.extend([p(text),p('解释范围',HEADING),
        p('当前实现对应贪心ASCC-DT-G：继承特征电导、固定候选预算、守恒软路由和训练内验证剪枝。候选K可通过敏感性分析考察，但主模型未实现逐节点自适应K、可学习分支电导或可微微调。相等固定分支电导下，能量代理E=(1+B)/2，与平衡惩罚存在代数重合，不能解释为硬件节能实测。'),
        p('EWDT仅依据所提供论文实现。对于高维SVD分量与原始属性的对应，本研究预先固定平方载荷回映规则；结果代表该高维复现版本，不宣称与作者未提供源码完全等价。AHDT按论文多叉算法实现，并明确记录与其链接二叉源码不同的部分；CCFDT自动带宽采用训练集正近邻平方距离中位数的平方根这一预定约定。'),
        p(f'NRDT、Ze-VNDT仅用于相关工作引用。{len(EXECUTIONS)}次程序执行（'+ '、'.join(EXECUTIONS)+'）用于验证相同统计方案的可复现性，不作为新增统计样本；各性能表的标准差来自三次完整折外预测。Recall与Sensitivity同义且同口径；在二分类宏平均下，Specificity也与Recall相等。')])
    story.extend(research_question_notes(root))
    write_pdf(out/'ASCC_实验结论.pdf',story)
    (out/'ASCC_实验结论.txt').write_text('\n\n'.join(statements)+'\n',encoding='utf-8')


def methods(root):
    root,inventory,datasets,main,means,summary,timing,primary=context(root);out=root/'reports'
    story=[p('ASCC高维单决策树实验数据报告',TITLE),p('本报告给出完整数据范围、比较条件、算法规则、指标定义及数值文件的对应关系。性能结果来自本研究保存的折外预测；参考文献只用于方法理解及图表版式。本轮实测以导师最终确认的六种单决策树为准；原研究方案中的其他基线及可微扩展不属于本轮实测内容，原方案作为研究背景保留。'),p('数据与划分',HEADING),
        p('沿用15个完整CSV，不删除原样本、不替换公开版本、不预先筛掉特征。每行最后一列为类别，前面为数值特征。D01至D15的对应关系见数据集表；文件名中的数字不替代实际读取的行列计数。类别按原始标签转字符串后的字典序编码，概率列按同一顺序保存。原CSV行号及OOF预测表的sample_index从1起；划分JSON中的样本索引和selected_features中的特征下标从0起。'),
        p('固定种子20261124、20261125、20261126；每次5折分层外层交叉验证，外层训练内3折选参，各算法均评估4种配置，以内部平均Macro-F1选取，精确并列时保留先出现配置。每次先拼接5个测试折，使每个样本恰好有一个预测，再算本次指标；不把逐折F1直接平均当作完整OOF F1。'),
        p('中位数填补和标准化仅拟合于相应训练子集。ASCC保留训练内20%分层验证样本用于剪枝，填补与标准化拟合于生长子集。所有方法的外层测试集和内层划分保持一致；算法自身的生长与停止方式按预定规则保留。'),p('六项指标',HEADING)]
    formulas=[['指标','逐类定义与汇总'],['Accuracy','预测正确样本数 / 总样本数，直接计算整体多类准确率'],['Precision','逐类 TP/(TP+FP)，再对全部类别取算术平均'],['Recall','逐类 TP/(TP+FN)，再宏平均'],['F1','逐类 2TP/(2TP+FP+FN)，再宏平均；不是先平均P、R再代入'],['Specificity','逐类 TN/(TN+FP)，再宏平均'],['Sensitivity','与Recall使用同一TP、FN和平均方式，数值相同']]
    story.extend([table(formulas,[100,420]),p('每类采用一对其余类的TP、TN、FP、FN。分母为零时该类指标记0。表中均值±标准差为3次完整OOF指标的均值±样本标准差，ddof=1。六表平均行先按每个原随机种子对15数据集等权平均，再计算3个种子均值的均值±样本标准差；不平均各数据集的标准差，不把软件执行数计作统计重复数。该标准差描述原三种子划分的波动，不是跨数据集的置信区间。最优加粗、次优划线，按未舍入值及1e-12容差判断并列。',SMALL),PageBreak(),p('算法规则与参数',HEADING)])
    descriptions=[
        ('ASCC','全部属性硬分裂筛选后，继承电导选Top-K进行软搜索；目标包含增益、能量代理和复杂度项；左右电流互补，叶概率加权混合，训练内验证剪枝。深度3/5，最小叶等效样本量1/2；固定K=16、beta=5、能量0.01、平衡项0、复杂度0.001、电导更新率0.1、L1项0.01、候选阈值上限64。叶阈值依据软路由电流折算，不表示每叶必须包含整数个独占样本。'),
        ('EWDT','训练内三分位离散化，多叉分裂，用过的属性沿路径移除，未见分支回退当前节点类分布。节点中心化SVD；w_j=sum_r(sigma_r V_rj^2)/sum_r sigma_r，按w_j乘信息增益率评分。深度3/5、最小叶1/2。平方载荷回映是预先固定的高维实现约定。'),
        ('AHDT','各属性自适应K-means，k=2至10，每k五次K-means++，聚类初始化种子固定42，最多300次迭代、tol=1e-4；该初始化种子与三次交叉验证划分种子分别记录。按论文绝对值轮廓系数选k，单例簇合并最近中心后细化，预测使用最近训练中心。根节点DR第30百分位过滤；节点DR与Relief对比自适应加权，Relief每节点重置种子42、逐特征抽取至多100个参考样本并使用5近邻。多叉分裂，路径移除已用属性，未见分支回退当前节点类分布。深度5/8、最小分裂样本10/20。'),
        ('CCFDT','在根训练集构建32近邻模糊图，子节点仅保留其内部已有边；支持与竞争形成冲突，再按冲突增益选择连续阈值。tau=0.5；Gaussian带宽gamma=sqrt(median(d^2))，其中d^2取根训练集32近邻中的正平方欧氏距离；无正距离时取1。该自动带宽估计规则为预定复现约定。增益与并列使用1e-12数值容差。深度3/5、最小叶1/2。'),
        ('ID3','真正的多叉信息增益ID3，训练内三分位离散化；已用属性沿路径移除；未知类别分支回退当前节点训练类分布。深度3/5、最小叶1/2。'),
        ('C4.5','调用Weka 3.8.6 J48，保留MDL修正、误差剪枝和子树提升；置信因子0.1/0.25，最小叶样本1/2。')]
    for name,description in descriptions:story.extend([p(name,HEADING),p(description)])
    story.extend([PageBreak(),p('实验设计与配套图表',HEADING),p(f'主性能实验为每次执行15×6×3×5=1350个外层模型结果、270行完整OOF指标；'+ '、'.join(EXECUTIONS)+f'共{len(EXECUTIONS)}次软件执行分别训练且分别保存，统计重复始终只有原3个随机种子，不合并为{3*len(EXECUTIONS)}次独立统计重复。最终主表使用R01，其余执行用于核对输入、调参、树和逐样本预测一致性。'),
        p('联合敏感性在外层第0折训练部分内再固定划出25%验证集，每数据集每重复分别测量K×beta的5×5网格及能量×深度的5×4网格，每轮2025个实际验证点。固定最小叶等效样本量2，关闭剪枝；K×beta固定深度3和能量0.01，能量×深度固定K16、beta5。单因素曲线取实测网格切片，不另用测试集挑参数。'),
        p('ASCC六项消融为no_energy、node_local、fixed_conductance、hard_route、no_complexity、no_pruning。另有同生长样本软/硬路由×有/无剪枝的2×2控制。消融参数继承完整模型，不为每个消融额外调参；解释时保留复合改变的限制。'),
        p('时间实验在其他训练进程结束后串行进行，每数据集六方法、同一个已选外层划分重复3次，均从原始训练数据重新拟合，包含预处理但不含内部调参和检查点读取；运行库、JVM与编译核先预热。C4.5包含跨语言数据转换，计时反映本工程完整管线开销。时间误差表示重复计时波动，不是预测泛化不确定性。'),
        p(timing_source_note(timing)),p(timing_variation_note(timing)),
        p('保留缺失及Gaussian噪声鲁棒性、混淆矩阵、ROC/PR、校准、树节点/叶节点/深度、特征稳定性、守恒残差和局部数据结构描述。鲁棒性只评估第0外折，三次重复，模型参数固定；各方法用相同原始扰动，噪声按共同外层训练集总体标准差缩放。混淆矩阵及ROC/PR将三次OOF合并，仅为相关重复的描述图。多分类曲线为micro一对其余类，不能当作表内逐重复macro-AUROC。'),
        p('全局柱状图误差线为15个数据集均值之间的标准误；各数据集性能图为3次完整OOF的样本标准差。树复杂度先取每重复5棵树的均值，再对3个重复均值求均值和标准差。特征Jaccard跨折配对是描述性量，双空集合不记为完美稳定，无法比较时明确标N/A。补充的电导排名仅比较仍有内部节点的自适应电导模型；根叶的默认全1电导及固定电导不参与该排名比较。'),
        p('统计比较以15个数据集为单位，给出Friedman总体检验、Nemenyi比较、平均排名、最佳/中间/最差次数及ASCC对五基线的效应、bootstrap区间和Holm校正。主检验族为Macro-F1，其他指标单列为探索性分析。全方法并列的数据集各记最佳，不再同时记最差。')])
    story.extend(research_question_notes(root));story.append(p('数值文件对应关系',HEADING))
    files=[['文件或目录','内容'],['data/*.csv','15个完整输入数据集，保留全部样本及特征'],['results/splits/*.json','外层和内层的原样本索引'],['executions/'+ '、'.join(EXECUTIONS)+'/results','每次执行的逐折预测、选参、结构和敏感性结果'],['tables/main_oof_repeat_results.csv','270行每数据集每算法每统计重复的完整OOF指标'],['tables/requested_models_average_seed_results.csv','每算法每指标的3个种子内15数据集等权均值'],['tables/requested_models_average_summary.csv','六指标平均行的未舍入均值、样本标准差与最优次优'],['tables/*__OOF_predictions.csv','每个样本的真实类、预测类和逐类概率，样本索引从1起'],['tables/plot_data/*.csv','对应每张图的数据点、误差线或网格数值'],['tables/selected_parameters.csv','每个外折选中参数及完整内部搜索记录'],['tables/serial_timing.csv','270次专用串行训练与预测计时'],['figures 与 reports','单图和成套PDF图册、对比表、结论与数据报告']]
    story.append(table(files,[220,300]));story.extend([p('参考文献',HEADING),
        p('[1] Deng S, Yuan W, Guan S, et al. A decision tree algorithm based on adaptive entropy of feature value importance. Big Data Research 40 (2025) 100530. DOI 10.1016/j.bdr.2025.100530.',SMALL),
        p('[2] Ma C, Yuan W, Zhang W, et al. Adaptive hybrid feature selection decision tree. Computing 108 (2026) 175. DOI 10.1007/s00607-026-01763-5.',SMALL),
        p('[3] Wang Y, Zhang Q, Shen L, et al. Class-conflict-aware fuzzy decision tree for continuous classification. Expert Systems with Applications 334 (2027) 134413. DOI 10.1016/j.eswa.2026.134413.',SMALL),
        p('[4] Wang C, Cui X, An S. Neighborhood rough decision tree. Information Sciences (2025) 122266. DOI 10.1016/j.ins.2025.122266. 仅作相关工作引用。',SMALL),
        p('[5] Dong H, Liu C, Chen X, Miao D. A multi-granularity decision tree algorithm based on variable precision rough sets and Zentropy. Applied Soft Computing (2025) 113851. DOI 10.1016/j.asoc.2025.113851. 仅作相关工作引用。',SMALL),
        p('[6] Quinlan J R. Induction of decision trees. Machine Learning 1(1) (1986) 81-106.',SMALL),
        p('[7] Quinlan J R. C4.5: Programs for machine learning. Elsevier, 2014 edition.',SMALL)])
    write_pdf(out/'ASCC_实验数据报告.pdf',story)


def data_tables(root):
    root,inventory,datasets,main,means,summary,timing,primary=context(root);out=root/'reports';t=root/'tables'
    story=[p('ASCC实验数据与补充对比表',TITLE),p('六项主要指标的逐数据集均值±标准差另见《ASCC 六算法六指标对比表》。本册补充数据集、参数、加权F1、树结构、时间、消融、敏感性与统计表；全部数值来自本次实验。'),p('表1 数据集与类别分布',HEADING)]
    story.append(table([['编号','数据集','样本','特征','类别','各类样本数']]+[[f'D{i:02}',m['dataset'],m['n'],m['p'],m['classes'],', '.join(str(v) for v in m['class_counts'].values())] for i,m in enumerate(inventory,1)], [38,150,60,65,48,150]))
    story.extend([p('类别顺序与各CSV的原始标签字符串编码一致；完整标签和样本数见data_inventory.csv。原始数据保留全部样本，没有将公开同名数据集替换进来。',SMALL),p('表2 原始输入示例',HEADING)])
    example=pd.read_csv(t/'input_data_examples.csv');example=example[example.dataset==datasets[0]]
    story.append(table([['数据集','原样本序号','特征1','特征2','特征3','类别']]+[[r.dataset,r.sample_index_1based,sec(r.feature_1),sec(r.feature_2),sec(r.feature_3),r.class_label] for r in example.itertuples()], [130,85,85,85,85,70]))
    story.extend([p('此表用于说明输入格式；完整15个CSV包含全部原样本及特征，样本序号从1起。',SMALL),PageBreak(),p('表3 模型参数与内部搜索',HEADING)])
    params=pd.read_csv(t/'selected_parameters.csv');rows=[['算法','参数配置','225个外折中的选中次数']]
    for name in ALGORITHMS:
        count=params[params.model==name].groupby('parameters').size()
        if count.sum()!=225:raise ValueError('Missing selected-parameter records')
        rows.extend([name,k,n] for k,n in count.items())
    story.append(table(rows,[85,480,120],padding=3));story.extend([p('每方法每外折均评估事先固定的4种配置，表中只列实际被选中的配置；所有内部验证得分见selected_parameters.csv。',SMALL),PageBreak(),p('表4 加权F1参考式对比',HEADING)])
    def comparison_cells(frame,value_key,direction=1):
        rows=[['数据集',*ALGORITHMS]];allmeans=[]
        for number,dataset in enumerate(datasets,1):
            group=frame[frame.dataset==dataset].set_index('model').reindex(ALGORITHMS)
            values=group[value_key+'_mean'].to_numpy();sd=group[value_key+'_std'].to_numpy();best,second=best_and_second(values*direction);allmeans.append(values)
            cells=[]
            for i in range(6):
                text=f'{values[i]:.3f} ± {sd[i]:.3f}'
                if best[i]:text='<b>'+text+'</b>'
                elif second[i]:text='<u>'+text+'</u>'
                cells.append(Paragraph(text,NUMBER))
            rows.append([f'D{number:02} {dataset}',*cells])
        average=np.mean(allmeans,axis=0);best,second=best_and_second(average*direction)
        rows.append(['平均',*[Paragraph(('<b>'+v(x)+'</b>') if best[i] else ('<u>'+v(x)+'</u>') if second[i] else v(x),NUMBER) for i,x in enumerate(average)]])
        return rows
    ds=pd.read_csv(t/'main_dataset_summary.csv');story.append(table(comparison_cells(ds,'f1_weighted'),[145]+[90]*6))
    story.append(p('加权F1为逐类F1按类别样本数加权，是参考表形式的补充项，主要比较仍使用Macro-F1。粗体最优、划线次优，平均行为数据集等权均值。',SMALL))
    tree=pd.read_csv(t/'tree_complexity_summary.csv')
    for label,key in [('节点数','nodes'),('叶节点数','leaves'),('最大深度','max_depth')]:
        story.extend([PageBreak(),p('树结构对比 '+label,HEADING),table(comparison_cells(tree,key,-1),[145]+[90]*6),
            p('每重复先对5棵外折树求均值，再计算3个重复均值的均值±样本标准差。粗体表示数值最小、划线表示次小；更小不等价于分类性能更优。',SMALL)])
    times=timing.groupby(['dataset','model'])[['fit_seconds','predict_seconds']].agg(['mean','std']);times.columns=['_'.join(x) for x in times.columns];times=times.reset_index()
    timing_variability(timing).to_csv(t/'serial_timing_variability.csv',index=False)
    for key,label in [('fit_seconds','训练'),('predict_seconds','预测')]:
        story.extend([PageBreak(),p('专用串行时间对比 '+label,HEADING)])
        rows=[['数据集',*ALGORITHMS]]
        for i,d in enumerate(datasets,1):
            a=times[times.dataset==d].set_index('model');rows.append([f'D{i:02} {d}',*[sec(a.loc[m,key+'_mean'])+' ± '+sec(a.loc[m,key+'_std'])+('*' if a.loc[m,key+'_std']>a.loc[m,key+'_mean'] else '') for m in ALGORITHMS]])
        average=times.groupby('model')[key+'_mean'].mean();rows.append(['平均',*[sec(average[m]) for m in ALGORITHMS]])
        story.extend([table(rows,[145]+[90]*6),p('单位秒；各数据集为同一已选外层划分上3次串行拟合的均值±样本标准差。平均行为15个数据集时间均值的等权平均。*表示该组合的样本标准差超过均值，不据此声称稳定的速度优势。详见serial_timing_variability.csv。',SMALL)])
    ab=pd.read_csv(t/'ablation_oof_repeat_results.csv');full=main[main.model=='ASCC'];combined=pd.concat([full,ab],ignore_index=True)
    story.extend([PageBreak(),p('ASCC消融 六指标与主模型差值',HEADING)])
    aggregate=combined.groupby(['dataset','model'])[list(METRICS)].mean().groupby('model').mean();rows=[['条件','Accuracy','Precision','Recall','F1','Specificity','Sensitivity']]
    rows.extend([m,*[v(aggregate.loc[m,k]) for k in METRICS]] for m in ['ASCC',*ABLATIONS]);story.extend([table(rows,[145]+[90]*6),p('本表为15个数据集均值等权汇总。逐数据集均值±标准差见ablation_dataset_summary.csv；所有条件继承同折完整ASCC参数。fixed_conductance同时取消筛选，no_pruning改变生长样本量，解释限制见数据报告。',SMALL)])
    controls=pd.read_csv(t/'pruning_control_2x2_summary.csv');control=controls.groupby('condition')[list(METRICS)+['root_leaf_fraction']].mean()
    story.extend([p('同生长样本 路由与剪枝控制',HEADING),table([['条件','Accuracy','Macro-F1','根叶比例']]+[[c,v(r.accuracy),v(r.f1_macro),v(r.root_leaf_fraction)] for c,r in control.iterrows()],[265,140,140,140]),p('固定相同生长与验证保留样本，比较软/硬路由和有/无剪枝。逐重复效应和交互作用见pruning_control_2x2_effects.csv。',SMALL),PageBreak(),p('联合敏感性实测网格 Macro-F1',HEADING)])
    sensitivity=pd.read_csv(t/'sensitivity_all_points.csv')
    for kind,first,second in [('K_beta','K','beta'),('energy_depth','能量系数','深度')]:
        grid=sensitivity[sensitivity.kind==kind].groupby(['dataset','first','second']).f1_macro.mean().groupby(['first','second']).mean().unstack()
        story.extend([p(kind,HEADING),table([[first+' / '+second,*[f'{x:g}' for x in grid.columns]]]+[[f'{idx:g}',*[v(x) for x in row]] for idx,row in grid.iterrows()],[130]+[100]*len(grid.columns))])
    story.append(p('表格为15数据集等权平均的训练内验证值；各数据集3个固定验证划分的六项指标、节点数和每个网格坐标均保存在sensitivity_all_points.csv。单因素曲线由相应固定坐标切片生成，二维热力图不插补数值。',SMALL))
    story.extend([PageBreak(),p('主要配对统计比较 Macro-F1',HEADING)])
    rows=[['ASCC对照','均值差','95%区间','胜 / 平 / 负','原始p','Holm p']]
    rows.extend([m,f'{r.mean_difference:+.4f}',f'[{r.ci_low:+.4f}, {r.ci_high:+.4f}]',f'{int(r.wins)} / {int(r.ties)} / {int(r.losses)}',f'{r.p_value:.4g}',f'{r.p_holm:.4g}'] for m,r in primary.iterrows())
    story.append(table(rows,[110,90,180,120,90,90]));story.append(p('差值为ASCC减对照；bootstrap以数据集为重采样单位，区间为未作同时校正的95%描述区间；Holm仅校正本主检验族的5个p值。',SMALL))
    omnibus=pd.read_csv(t/'statistical_tests.csv');story.extend([p('Friedman总体检验与Nemenyi临界差',HEADING),table([['指标','Friedman统计量','p','Nemenyi CD']]+[[r.metric,sec(r.friedman_statistic),sec(r.friedman_p),sec(r.nemenyi_critical_difference)] for r in omnibus.itertuples()],[210,160,160,160])])
    counts=pd.read_csv(t/'best_middle_worst_counts.csv');rows=[['指标','算法','平均排名','最佳','中间','最差']]
    for metric in METRICS:
        selected=counts[counts.metric==metric].set_index('model')
        ranks=pd.read_csv(t/('ranks_'+metric+'.csv')).set_index('dataset').loc['平均排名']
        for model in ALGORITHMS:
            values=[int(selected.loc[model,k]) for k in ['best','middle','worst']]
            if sum(values)!=15:raise ValueError('Best/middle/worst counts must cover fifteen datasets')
            rows.append([metric,model,v(ranks[model]),*values])
    story.extend([p('六指标排名与最佳中间最差次数',HEADING),table(rows,[180,100,115,95,95,95]),p('并列按1e-12容差处理；全方法相同时各记最佳，不再同时记最差。每种方法、每项指标的三类次数总和为15。各指标逐数据集排名和探索性配对比较见对应CSV。',SMALL)])
    write_pdf(out/'ASCC_实验数据与补充对比表.pdf',story,wide=True)


def build(root):
    conclusions(root);methods(root);data_tables(root)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path);build(parser.parse_args().root)
