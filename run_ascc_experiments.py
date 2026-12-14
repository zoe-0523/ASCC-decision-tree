"""Fresh ASCC ablations, same-growth controls and joint sensitivity grids.

Runs the accepted software executions. Sensitivity uses only the training portion
of outer fold zero. Test labels never select sensitivity settings. Timing
inside these parallel jobs is diagnostic, not the serial timing comparison.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys
import time
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import numpy as np
from joblib import Parallel, delayed
from sklearn.model_selection import train_test_split
from six_metrics import probability_metrics
from study_contract import EXECUTIONS, require_algorithms

ROOT = Path(__file__).resolve().parents[1]
PREVIOUS = ROOT
sys.path.insert(0, str(PREVIOUS / 'source'))
import run_research as rr


def scores(y, prob):
    values = rr.metrics(y, prob)
    independent = probability_metrics(y, prob)
    for key in ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro']:
        assert abs(values[key] - independent[key]) < 1e-12
    return {**values, **independent}


def one_dataset(execution, meta):
    require_algorithms(['ASCC'])
    root = ROOT / 'executions' / execution
    rr.ROOT = root
    assert hashlib.sha256((root / 'data' / meta['file']).read_bytes()).hexdigest() == meta['sha256']
    X, y, classes = rr.load_data(meta)
    splits = rr.splitfile(meta, X, y)
    context = dict(dataset=meta['dataset'], execution=execution,
                   data_sha256=meta['sha256'], classes=classes.tolist(),
                   execution_type='fresh training in this software execution')
    for split in splits:
        r, f = split['repeat'], split['fold']
        tr, te = np.array(split['train']), np.array(split['test'])
        seed = split['seed'] + f
        main_path = root / 'results/main' / f"{meta['dataset']}__r{r}f{f}__ASCC.json"
        main = json.loads(main_path.read_text())
        assert main['execution'] == execution and main['data_sha256'] == meta['sha256']
        assert main['test_indices'] == te.tolist()
        base = dict(**context, repeat=r, fold=f, seed=seed, test_indices=te.tolist(),
                    y_true=y[te].tolist(), params=main['params'])
        for variant in [*rr.VARIANTS, 'no_pruning_same_growth', 'hard_route_no_pruning_same_growth']:
            folder = 'ablation' if variant in rr.VARIANTS else 'pruning_control'
            path = root / 'results' / folder / f"{meta['dataset']}__r{r}f{f}__{variant}.json"
            if path.exists():
                saved = json.loads(path.read_text())
                for key in ['execution', 'data_sha256', 'test_indices', 'params']:
                    assert saved[key] == base[key]
                continue
            prob, details = rr.fit_once('ASCC', main['params'], X[tr], y[tr], X[te], seed, variant=variant)
            if folder == 'pruning_control':
                assert details['growth_n'] == main['growth_n']
                assert details['validation_holdout_n'] == main['pruning_n']
                reference = main if variant == 'no_pruning_same_growth' else json.loads(
                    (root / 'results/ablation' / f"{meta['dataset']}__r{r}f{f}__hard_route.json").read_text())
                assert details['nodes'] == reference['audit']['nodes_before_pruning']
            rr.dump(path, dict(**base, variant=variant, probabilities=prob.tolist(),
                              metrics=scores(y[te], prob), **details))
        print('ASCC_ABLATIONS_AND_CONTROLS', execution, meta['dataset'], r, f, flush=True)
    for repeat in range(3):
        split = next(s for s in splits if s['repeat'] == repeat and s['fold'] == 0)
        train = np.array(split['train'])
        a, b = train_test_split(train, test_size=.25, stratify=y[train], random_state=split['seed'] + 777)
        assert not set(a) & set(b) and not (set(a) | set(b)) & set(split['test'])
        assert set(a) | set(b) == set(train)
        for kind in ['K_beta', 'energy_depth']:
            path = root / 'results/sensitivity' / f"{meta['dataset']}__r{repeat}__{kind}.json"
            if path.exists():
                saved = json.loads(path.read_text())
                assert saved['execution'] == execution and saved['data_sha256'] == meta['sha256']
                assert saved['train'] == a.tolist() and saved['validation'] == b.tolist()
                continue
            pairs = ([(k, beta) for k in [4, 8, 16, 32, 64] for beta in [1., 2., 5., 10., 20.]]
                     if kind == 'K_beta' else [(e, d) for e in [0., .001, .01, .05, .1] for d in [2, 3, 4, 5]])
            values = []
            for first, second in pairs:
                params = dict(max_depth=3, min_samples_leaf=2)
                if kind == 'K_beta':
                    params.update(candidate_k=first, beta=second)
                else:
                    params.update(energy_weight=first, max_depth=second)
                prob, detail = rr.fit_once('ASCC', params, X[a], y[a], X[b], split['seed'] + 777, variant='no_pruning')
                values.append(dict(first=first, second=second, y_true=y[b].tolist(),
                                   probabilities=prob.tolist(), **scores(y[b], prob),
                                   fit_seconds=detail['fit_seconds'], nodes=detail['nodes'], audit=detail['audit']))
            rr.dump(path, dict(**context, repeat=repeat, kind=kind, train=a.tolist(),
                               validation=b.tolist(), excluded_outer_test=split['test'], values=values))
            print('ASCC_JOINT_SENSITIVITY', execution, meta['dataset'], repeat, kind, flush=True)
    return execution, meta['dataset']


def main(jobs):
    if jobs < 1 or not __debug__:
        raise ValueError('Positive jobs and assertions required')
    inventory = json.loads((PREVIOUS / 'results/data_inventory.json').read_text())
    pending = [(e, m) for e in EXECUTIONS for m in inventory]
    complete = set()
    status = ROOT / 'private/ascc_experiments_status.json'
    while pending:
        ready = []
        for execution, meta in pending:
            folder = ROOT / 'executions' / execution / 'results/main'
            if all((folder / f"{meta['dataset']}__r{r}f{f}__ASCC.json").exists()
                   for r in range(3) for f in range(5)):
                ready.append((execution, meta))
            if len(ready) == jobs:
                break
        rr.dump(status, dict(status='RUNNING' if ready else 'WAITING_FOR_MAIN_PARAMETERS',
                             dataset_phases_completed=len(complete), dataset_phases_expected=len(EXECUTIONS)*len(inventory),
                             current=[(e, m['dataset']) for e, m in ready],
                             complete_requested_algorithm_executions=0))
        if not ready:
            time.sleep(10)
            continue
        done = Parallel(n_jobs=jobs)(delayed(one_dataset)(execution, meta) for execution, meta in ready)
        complete.update(done)
        pending = [(e, m) for e, m in pending if (e, m['dataset']) not in complete]
    for execution in EXECUTIONS:
        results = ROOT / 'executions' / execution / 'results'
        assert len(list((results / 'ablation').glob('*.json'))) == 1350
        assert len(list((results / 'pruning_control').glob('*.json'))) == 450
        assert len(list((results / 'sensitivity').glob('*.json'))) == 90
    rr.dump(status, dict(status='COMPLETED', executions=len(EXECUTIONS), dataset_phases_completed=len(EXECUTIONS)*len(inventory),
                         ablation_records_per_execution=1350, pruning_control_records_per_execution=450,
                         sensitivity_panels_per_execution=90, sensitivity_fits_per_execution=2025,
                         complete_requested_algorithm_executions=0))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--jobs', type=int, default=2)
    main(parser.parse_args().jobs)
