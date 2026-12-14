"""Independent raw-prediction checks and strict complete-OOF reconstruction.

OOF scores are calculated after joining all five test folds, not by averaging
fold scores. Software execution IDs remain separate statistical cohorts.
"""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             multilabel_confusion_matrix)
from sklearn.model_selection import StratifiedKFold
from study_contract import ALGORITHMS, METRICS, EXECUTIONS, ABLATIONS, CONTROLS, require_algorithms


def independently_score(y, probability):
    y = np.asarray(y)
    probability = np.asarray(probability, dtype=float)
    if probability.ndim != 2 or len(y) != len(probability) or not len(y):
        raise ValueError('Invalid prediction shape')
    if not np.isfinite(probability).all() or np.any(probability < 0):
        raise ValueError('Nonfinite or negative probability')
    if not np.allclose(probability.sum(axis=1), 1, rtol=0, atol=1e-10):
        raise ValueError('Probability rows do not sum to one')
    if not np.issubdtype(y.dtype, np.integer) or np.any(y < 0) or np.any(y >= probability.shape[1]):
        raise ValueError('Labels must index the declared probability columns')
    prediction = probability.argmax(axis=1)
    labels = np.arange(probability.shape[1])
    p, r, f, _ = precision_recall_fscore_support(y, prediction, labels=labels, average='macro', zero_division=0)
    matrices = multilabel_confusion_matrix(y, prediction, labels=labels)
    negatives = matrices[:, 0, :].sum(axis=1)
    sp = np.divide(matrices[:, 0, 0], negatives, out=np.zeros(len(labels)), where=negatives > 0).mean()
    return dict(accuracy=float(accuracy_score(y, prediction)), precision_macro=float(p),
                recall_macro=float(r), f1_macro=float(f), specificity_macro=float(sp), sensitivity_macro=float(r))


def join_oof(rows, y, n_classes):
    y = np.asarray(y)
    folds = [row['fold'] for row in rows]
    if len(rows) != 5 or set(folds) != set(range(5)):
        raise ValueError('Exactly the five distinct outer test folds are required')
    if len({row['repeat'] for row in rows}) != 1:
        raise ValueError('Cannot mix statistical repetitions')
    if len({row.get('execution') for row in rows}) != 1:
        raise ValueError('Cannot pool software executions')
    if len({row.get('model', row.get('variant')) for row in rows}) != 1:
        raise ValueError('Cannot pool algorithms or variants')
    counts = np.zeros(len(y), dtype=int)
    probability = np.full((len(y), n_classes), np.nan)
    for row in rows:
        indices = np.asarray(row['test_indices'], dtype=int)
        if indices.ndim != 1 or not len(indices) or len(np.unique(indices)) != len(indices):
            raise ValueError('Missing or duplicate test indices inside a fold')
        if np.any(indices < 0) or np.any(indices >= len(y)):
            raise ValueError('Out-of-range test indices')
        if row['y_true'] != y[indices].tolist():
            raise ValueError('Test label order differs from the input CSV')
        values = np.asarray(row['probabilities'], dtype=float)
        if values.shape != (len(indices), n_classes):
            raise ValueError('Probability class count differs from the input CSV')
        independently_score(y[indices], values)
        counts[indices] += 1
        probability[indices] = values
    if not np.all(counts == 1):
        raise ValueError('Each sample must have exactly one OOF prediction per repetition')
    return probability, independently_score(y, probability)


def check_split(split, n_samples):
    universe = set(range(n_samples))
    train, test = split['train'], split['test']
    if len(train) != len(set(train)) or len(test) != len(set(test)):
        raise ValueError('Duplicate split indices')
    if set(train) & set(test) or set(train) | set(test) != universe:
        raise ValueError('Outer split is not a disjoint complete partition')
    if len(split['inner']) != 3:
        raise ValueError('Expected the locked three inner folds')
    validation = []
    for inner in split['inner']:
        a, b = inner['train'], inner['validation']
        if len(a) != len(set(a)) or len(b) != len(set(b)):
            raise ValueError('Duplicate inner split indices')
        if set(a) & set(b) or set(a) | set(b) != set(train):
            raise ValueError('Inner split crosses the outer training boundary')
        validation.extend(b)
    if sorted(validation) != sorted(train):
        raise ValueError('Inner validation folds do not cover the outer training set exactly once')


def check_locked_splits(splits,y):
    dummy=np.zeros((len(y),1));expected=[]
    for repeat,seed in enumerate([20261124,20261125,20261126]):
        for fold,(train,test) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed).split(dummy,y)):
            inner=[dict(train=train[a].tolist(),validation=train[b].tolist())
                   for a,b in StratifiedKFold(3,shuffle=True,random_state=seed+fold+100).split(dummy[train],y[train])]
            expected.append(dict(repeat=repeat,seed=seed,fold=fold,train=train.tolist(),test=test.tolist(),inner=inner))
    if splits!=expected:raise ValueError('Splits or seeds differ from the locked original design')


def check_tuning(row):
    name=row['model']
    if name=='C4.5':expected=[dict(confidence_factor=c,min_samples_leaf=l) for c in [.1,.25] for l in [1,2]]
    elif name=='AHDT':expected=[dict(max_depth=d,min_samples_split=s) for d in [5,8] for s in [10,20]]
    else:expected=[dict(max_depth=d,min_samples_leaf=l) for d in [3,5] for l in [1,2]]
    trials=row['tuning']
    if len(trials)!=4 or [t['params'] for t in trials]!=expected:raise ValueError('Method grid differs from its four locked configurations')
    means=[]
    for t in trials:
        values=np.asarray(t['inner_scores'],dtype=float)
        if values.shape!=(3,) or not np.isfinite(values).all() or np.any(values<0) or np.any(values>1):raise ValueError('Invalid three-fold tuning scores')
        mean=float(values.mean());means.append(mean)
        if abs(mean-t['mean'])>1e-12:raise ValueError('Tuning mean differs from saved inner scores')
    if row['params']!=expected[int(np.argmax(means))]:raise ValueError('Selected parameters violate first-max inner-CV rule')


def check_same_growth(row,main,split,y):
    """Reconstruct the growth split, rather than checking only sample counts."""
    from sklearn.model_selection import train_test_split
    train=np.asarray(split['train'],dtype=int);local_y=np.asarray(y)[train]
    growth=np.arange(len(train));validation=np.array([],dtype=int)
    seed=split['seed']+split['fold']
    if np.bincount(local_y).min()>=2 and int(np.ceil(len(train)*.2))>=len(np.unique(local_y)):
        growth,validation=train_test_split(growth,test_size=.2,stratify=local_y,random_state=seed)
    if row['growth_indices_local']!=growth.tolist() or row['validation_indices_local']!=validation.tolist():
        raise ValueError('Control growth/holdout membership differs from the main training protocol')
    if (row['params']!=main['params'] or row['seed']!=seed or row['growth_n']!=main['growth_n']
        or row['growth_n']!=len(growth) or row['validation_holdout_n']!=len(validation)
        or row['validation_holdout_n']!=main['pruning_n'] or row['pruning_n']!=0):
        raise ValueError('Control parameters or same-growth sample counts differ')


def complete_experiment_groups(keys):
    expected={(('main' if model in {'ASCC','ID3','C4.5'} else 'literature'),model,r)
              for model in ALGORITHMS for r in range(3)}
    expected.update(('ablation',variant,r) for variant in ABLATIONS for r in range(3))
    expected.update(('pruning_control',variant,r) for variant in CONTROLS for r in range(3))
    if set(keys)!=expected:
        raise ValueError('Missing or unexpected method/repetition/ablation/control groups: '+str(sorted(expected-set(keys))))


def audit(execution_root, require_complete=False):
    root = Path(execution_root)
    execution = root.name
    if execution not in EXECUTIONS:
        raise ValueError('Unknown software execution')
    inventory = json.loads((root / 'results/data_inventory.json').read_text())
    if len(inventory) != 15 or len({m['dataset'] for m in inventory}) != 15:
        raise ValueError('Expected fifteen unique actual datasets')
    checked = panels = panel_fits = joined = 0
    maximum = 0.
    by_dataset = {}
    for meta in inventory:
        source = root / 'data' / meta['file']
        if hashlib.sha256(source.read_bytes()).hexdigest() != meta['sha256']:
            raise ValueError('Input dataset bytes changed: ' + meta['dataset'])
        data = pd.read_csv(source, header=None)
        classes, y = np.unique(data.iloc[:, -1].astype(str), return_inverse=True)
        if len(data)!=meta['n'] or data.shape[1]-1!=meta['p'] or len(classes)!=meta['classes']:
            raise ValueError('Actual input dimensions or classes differ from the inventory')
        splitfile = root / 'results/splits' / (meta['dataset'] + '.json')
        if not splitfile.exists():
            if require_complete:
                raise ValueError('Missing splits: ' + meta['dataset'])
            continue
        splits = json.loads(splitfile.read_text())
        if len(splits) != 15 or {(s['repeat'], s['fold']) for s in splits} != {(r, f) for r in range(3) for f in range(5)}:
            raise ValueError('Unexpected split keys')
        for split in splits:
            check_split(split, len(y))
        check_locked_splits(splits,y)
        lookup = {(s['repeat'], s['fold']): s for s in splits}
        groups = {}
        for folder in ['main', 'literature', 'ablation', 'pruning_control']:
            for path in (root / 'results' / folder).glob(meta['dataset'] + '__*.json'):
                row = json.loads(path.read_text())
                if row['dataset'] != meta['dataset'] or row['execution'] != execution or row['data_sha256'] != meta['sha256']:
                    raise ValueError('Result provenance mismatch: ' + str(path))
                if row['classes'] != classes.tolist():
                    raise ValueError('Probability class order mismatch: ' + str(path))
                if folder in {'main', 'literature'}:
                    require_algorithms([row['model']])
                    expected_folder='main' if row['model'] in {'ASCC','ID3','C4.5'} else 'literature'
                    if folder!=expected_folder:raise ValueError('Wrong result folder for the declared algorithm')
                    check_tuning(row)
                elif row['variant'] not in (ABLATIONS if folder=='ablation' else CONTROLS):
                    raise ValueError('Unexpected ASCC ablation or control variant')
                split = lookup[row['repeat'], row['fold']]
                if row['test_indices'] != split['test'] or row['y_true'] != y[split['test']].tolist():
                    raise ValueError('Test order or labels mismatch: ' + str(path))
                if folder in {'ablation','pruning_control'}:
                    main_path=root/'results/main'/f"{meta['dataset']}__r{row['repeat']}f{row['fold']}__ASCC.json"
                    main=json.loads(main_path.read_text())
                    if row['params']!=main['params'] or row['seed']!=split['seed']+split['fold']:
                        raise ValueError('ASCC variant does not inherit its main-fold parameters and seed')
                if folder=='pruning_control':
                    check_same_growth(row,main,split,y)
                    reference=main
                    if row['variant']=='hard_route_no_pruning_same_growth':
                        reference=json.loads((root/'results/ablation'/f"{meta['dataset']}__r{row['repeat']}f{row['fold']}__hard_route.json").read_text())
                    if row['nodes']!=reference['audit']['nodes_before_pruning']:
                        raise ValueError('Unpruned control differs from the corresponding pre-pruning tree')
                expected = independently_score(row['y_true'], row['probabilities'])
                for key in METRICS:
                    error = abs(row['metrics'][key] - expected[key])
                    maximum = max(maximum, error)
                    if error > 1e-12:
                        raise ValueError(f'Metric mismatch: {path} {key} {error}')
                if any(error > 1e-12 for error in row.get('repeat_probability_errors', [])):
                    raise ValueError('Repeat prediction mismatch: ' + str(path))
                for key, value in row.get('audit', {}).items():
                    if 'conservation_residual' in key or key == 'leaf_total_current_error':
                        if not np.isfinite(value) or value >= 1e-10:
                            raise ValueError('Current conservation constraint failed')
                key = folder, row.get('model', row.get('variant')), row['repeat']
                groups.setdefault(key, []).append(row)
                checked += 1
        oof = []
        for (folder, method, repeat), rows in groups.items():
            if len(rows)>5 or len({r['fold'] for r in rows})!=len(rows):
                raise ValueError('Duplicate result fold within a method/repetition')
            if len(rows) == 5:
                _, metrics = join_oof(rows, y, len(classes))
                joined += 1
                if folder in {'main', 'literature'}:
                    oof.append(dict(dataset=meta['dataset'], model=method, repeat=repeat, execution=execution, **metrics))
            elif require_complete:
                raise ValueError('Incomplete five-fold OOF group')
        if require_complete:complete_experiment_groups(groups)
        sensitivity_keys=set()
        for path in (root / 'results/sensitivity').glob(meta['dataset'] + '__*.json'):
            row = json.loads(path.read_text())
            if row['kind'] not in {'K_beta','energy_depth'}:
                raise ValueError('Unknown joint sensitivity experiment')
            if row['dataset']!=meta['dataset'] or row['execution'] != execution or row['data_sha256'] != meta['sha256']:
                raise ValueError('Sensitivity provenance mismatch')
            key=row['repeat'],row['kind']
            if key in sensitivity_keys:raise ValueError('Duplicate sensitivity repetition/pair panel')
            sensitivity_keys.add(key)
            outer = lookup[row['repeat'], 0]
            a, b = set(row['train']), set(row['validation'])
            if a & b or a | b != set(outer['train']) or row['excluded_outer_test'] != outer['test']:
                raise ValueError('Sensitivity crosses training/test boundary')
            expected_pairs = ({(k, beta) for k in [4, 8, 16, 32, 64] for beta in [1., 2., 5., 10., 20.]}
                              if row['kind'] == 'K_beta' else {(e, d) for e in [0., .001, .01, .05, .1] for d in [2, 3, 4, 5]})
            if len(row['values']) != len(expected_pairs) or {(v['first'], v['second']) for v in row['values']} != expected_pairs:
                raise ValueError('Joint sensitivity grid is incomplete or duplicated')
            for value in row['values']:
                if value['y_true'] != y[row['validation']].tolist():
                    raise ValueError('Sensitivity validation labels differ')
                expected = independently_score(value['y_true'], value['probabilities'])
                for key in METRICS:
                    error = abs(value[key] - expected[key]); maximum = max(maximum, error)
                    if error > 1e-12:
                        raise ValueError('Sensitivity metric mismatch')
                panel_fits += 1
            panels += 1
        if require_complete and sensitivity_keys!={(r,k) for r in range(3) for k in ['K_beta','energy_depth']}:
            raise ValueError('Missing sensitivity experiment for this dataset')
        by_dataset[meta['dataset']] = oof
    all_oof = [r for rows in by_dataset.values() for r in rows]
    if require_complete:
        from comparison_tables import validate_results
        validate_results(pd.DataFrame(all_oof), [m['dataset'] for m in inventory])
        if panels != 90 or panel_fits != 2025:
            raise ValueError('Missing sensitivity panels')
        for folder, expected in [('ablation', 1350), ('pruning_control', 450)]:
            if len(list((root / 'results' / folder).glob('*.json'))) != expected:
                raise ValueError('Missing ASCC ' + folder + ' records')
    return dict(status='PASS', execution=execution, raw_prediction_records_checked=checked,
                sensitivity_panels_checked=panels, sensitivity_fits_checked=panel_fits,
                complete_oof_groups_checked=joined, main_oof_groups_checked=len(all_oof),
                six_metric_maximum_error=float(maximum),
                complete_requested_algorithm_execution=require_complete), all_oof


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('execution_root', type=Path)
    parser.add_argument('--require-complete', action='store_true')
    args = parser.parse_args()
    result, _ = audit(args.execution_root, args.require_complete)
    print(json.dumps(result, indent=2))
