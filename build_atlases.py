"""Vector-preserving core/complete figure atlases and a concise figure index."""
from pathlib import Path
import csv
import fitz

CORE=('G01_performance','G02_macroF1_heatmap','S01_joint_2D_global','G08_single_factor','G03_runtime','G06_ablation')
CAPTIONS={'G01_performance':'六种单树六项指标','G02_macroF1_heatmap':'十五数据集宏平均F1','S01_joint_2D_global':'二维参数联合敏感性',
    'G08_single_factor':'K和beta单因素分析','G03_runtime':'串行训练与预测时间','G06_ablation':'ASCC六项消融',
    'G08b_energy_depth_factors':'能量系数与深度单因素分析'}


def merge(files,target):
    result=fitz.open();toc=[]
    for path in files:
        source=fitz.open(path)
        if len(source)!=1:raise ValueError('A single-figure PDF must have exactly one page')
        number=len(result)+1;page=result.new_page(width=841.8898,height=595.2756)
        page.show_pdf_page(fitz.Rect(24,24,817.8898,565.2756),source,0,keep_proportion=True)
        page.insert_text((785,582),f'{number} / {len(files)}',fontsize=8,fontname='helv')
        toc.append([1,CAPTIONS.get(path.stem,path.stem),number])
    result.set_toc(toc);result.set_metadata({'title':target.stem,'author':'ASCC研究'})
    result.save(target,garbage=4,deflate=True);result.close()


def build(root):
    root=Path(root);fig=root/'figures';reports=root/'reports';reports.mkdir(exist_ok=True)
    files=sorted(fig.glob('*.pdf'))
    if not files or any(not (fig/(name+'.pdf')).exists() for name in CORE):raise ValueError('Missing core measured figure')
    for p in files:
        if not (fig/(p.stem+'.png')).exists() or not (root/'tables/plot_data'/(p.stem+'.csv')).exists():
            raise ValueError('Missing figure image or numerical source')
    ordered=[fig/(n+'.pdf') for n in CORE]+[p for p in files if p.stem not in CORE]
    merge([fig/(n+'.pdf') for n in CORE],reports/'ASCC_必需实验主图_6页.pdf')
    merge(ordered,reports/'ASCC_完整实验图册.pdf')
    with (root/'tables/figure_index.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['page','figure','caption','numeric_source','core']);writer.writeheader()
        writer.writerows(dict(page=i,figure=p.stem,caption=CAPTIONS.get(p.stem,p.stem),
            numeric_source='plot_data/'+p.stem+'.csv',core=p.stem in CORE) for i,p in enumerate(ordered,1))
    return len(ordered)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path);build(parser.parse_args().root)
