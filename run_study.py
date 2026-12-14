"""Run the six-tree study in a new output directory, preserving delivered results."""
from pathlib import Path
from datetime import datetime
import argparse,hashlib,json,os,shutil,subprocess,sys
from study_contract import EXECUTIONS
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
ROOT=Path(__file__).resolve().parents[1]


def launch(jobs,in_place=False,check_only=False):
    if not __debug__ or jobs<1:raise ValueError('Enable assertions and use positive jobs')
    inventory=json.loads((ROOT/'results/data_inventory.json').read_text())
    if len(inventory)!=15:raise ValueError('Fifteen original datasets are required')
    for meta in inventory:
        if hashlib.sha256((ROOT/'data'/meta['file']).read_bytes()).hexdigest()!=meta['sha256']:
            raise ValueError('Dataset bytes differ: '+meta['dataset'])
    if check_only:
        subprocess.run([sys.executable,'-m','unittest','discover','-s',str(ROOT/'source'),'-p','test_*.py','-q'],check=True)
        from research_models import WekaC45
        import numpy as np
        WekaC45().fit(np.array([[0.],[1.],[2.],[3.]]),np.array([0,0,1,1]))
        print('PYTHON_IMPORTS_TESTS_J48_AND_15_DATASET_HASHES_PASS; full experiments are a separate command',flush=True)
        return
    if not in_place:
        target=ROOT/'reruns'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        (target/'results').mkdir(parents=True);shutil.copytree(ROOT/'source',target/'source',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        if (ROOT/'reference_source').exists():
            shutil.copytree(ROOT/'reference_source',target/'reference_source',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        shutil.copytree(ROOT/'data',target/'data');shutil.copy2(ROOT/'results/data_inventory.json',target/'results/data_inventory.json')
        subprocess.run([sys.executable,str(target/'source/run_study.py'),'--in-place','--jobs',str(jobs)],cwd=target,check=True)
        return
    private=ROOT/'private';private.mkdir(exist_ok=True)
    from run_shared_baselines import setup
    setup()
    stages=[('shared','run_shared_baselines.py',['--jobs',str(jobs)]),
            ('ccfdt','run_ccfdt_experiment.py',['--jobs',str(jobs)]),
            ('ewdt','run_ewdt_experiment.py',['--jobs',str(jobs)]),
            ('ahdt','run_ahdt_experiment.py',['--jobs',str(jobs)]),
            ('ascc_extras','run_ascc_experiments.py',['--jobs',str(jobs)]),
            ('j48_features','run_j48_feature_metadata.py',[]),('robustness','run_robustness_experiment.py',[])]
    records=[]
    for name,file,args in stages:
        print('START',name,flush=True)
        child=subprocess.Popen([sys.executable,str(ROOT/'source'/file),*args],cwd=ROOT)
        code=child.wait();records.append(dict(name=name,pid=child.pid,returncode=code,alive=False))
        if code:raise RuntimeError('Stage failed: '+name)
    (private/'run_live_state.json').write_text(json.dumps(dict(status='FINAL_AUDIT_AND_SERIAL_TIMING',accepted_executions=list(EXECUTIONS),processes=records)))
    from audit_execution import audit
    from audit_robustness import audit as robust_audit
    from analyze_complete_execution import main as analyze
    from extended_analysis import build as extended
    from research_question_evidence import build as question_evidence
    reference={}
    import numpy as np
    for execution in EXECUTIONS:
        root=ROOT/'executions'/execution;audit(root,require_complete=True);robust_audit(root,complete=True)
        for folder in ['main','literature','ablation','pruning_control','sensitivity','robustness']:
            for path in (root/'results'/folder).glob('*.json'):
                row=json.loads(path.read_text());key=folder,path.name
                if key not in reference:reference[key]=row;continue
                a=reference[key]
                if folder in {'sensitivity','robustness'}:
                    for left,right in zip(a['values'],row['values']):np.testing.assert_array_equal(left['probabilities'],right['probabilities'])
                else:
                    for field in ['params','test_indices','y_true','classes']:
                        if a[field]!=row[field]:raise ValueError('Cross-execution result differs: '+str(key))
                    if 'tuning' in row and a['tuning']!=row['tuning']:raise ValueError('Cross-execution model selection differs')
                    np.testing.assert_array_equal(a['probabilities'],row['probabilities'])
        analyze(root);extended(root);question_evidence(root)
    # Use the same dedicated timing adapter and current chart/report generators.
    from run_serial_timing import run as timing
    timing()
    root=ROOT/'executions/R01'
    from build_current_figures import build as figures
    from build_atlases import build as atlases
    from teacher_documents import build as documents
    figures(root);atlases(root);documents(root)
    print('ACCEPTED_SOFTWARE_EXECUTIONS_COMPLETED',list(EXECUTIONS),'outputs:',root,flush=True)
    print('Review regenerated figure/report pages before publication.',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--jobs',type=int,default=1)
    parser.add_argument('--in-place',action='store_true',help=argparse.SUPPRESS);parser.add_argument('--check-only',action='store_true')
    args=parser.parse_args();launch(args.jobs,args.in_place,args.check_only)
