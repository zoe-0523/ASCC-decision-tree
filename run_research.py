"""Shared training utilities for the six single-tree study."""
import os
import argparse, hashlib, json, platform, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_recall_fscore_support, log_loss, roc_auc_score, confusion_matrix
from research_models import FastASCC, HardASCC, NodeLocalASCC, WekaC45
ROOT = Path(__file__).resolve().parents[1]
SEEDS = [20261124, 20261125, 20261126]
METRICS = ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro', 'precision_weighted', 'recall_weighted', 'f1_weighted', 'balanced_accuracy', 'log_loss', 'brier', 'ece', 'auroc']
BASE = dict(candidate_k=16, beta=5.0, energy_weight=0.01, balance_weight=0.0, complexity_weight=0.001, max_thresholds=64, standardize=False)

def dump(path, obj):
    import uuid
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)

def datasets():
    return json.loads((ROOT / 'results/data_inventory.json').read_text(encoding='utf-8'))

def load_data(meta):
    df = pd.read_csv(ROOT / 'data' / meta['file'], header=None)
    X = df.iloc[:, :-1].to_numpy(dtype=float)
    names, y = np.unique(df.iloc[:, -1].astype(str), return_inverse=True)
    names = names.astype(str)
    return (X, y, names)

def grid(name):
    if name == 'C4.5-J48':
        return [dict(confidence_factor=c, min_samples_leaf=l) for c in [0.1, 0.25] for l in [1, 2]]
    return [dict(max_depth=d, min_samples_leaf=l) for d in [3, 5] for l in [1, 2]]

def model(name, params, variant='full'):
    if name == 'ASCC':
        p = {**BASE, **params}
        cls = FastASCC
        if variant == 'node_local':
            cls = NodeLocalASCC
        if variant == 'fixed_conductance':
            p.update(conductance_lr=0.0)
        if variant == 'no_energy':
            p.update(energy_weight=0.0)
        if variant == 'no_complexity':
            p.update(complexity_weight=0.0)
        if variant in ['hard_route', 'hard_route_no_pruning_same_growth']:
            cls = HardASCC
        return cls(**p)
    if name == 'C4.5-J48':
        return WekaC45(**params)
    raise ValueError(name)

def metrics(y, prob):
    pred = prob.argmax(axis=1)
    labels = np.arange(prob.shape[1])
    out = {'accuracy': float(accuracy_score(y, pred)), 'balanced_accuracy': float(balanced_accuracy_score(y, pred)), 'log_loss': float(log_loss(y, prob, labels=labels)), 'brier': float(np.mean(np.sum((prob - np.eye(prob.shape[1])[y]) ** 2, axis=1)))}
    for average in ['macro', 'weighted']:
        p, r, f, _ = precision_recall_fscore_support(y, pred, labels=labels, average=average, zero_division=0)
        out.update({f'precision_{average}': float(p), f'recall_{average}': float(r), f'f1_{average}': float(f)})
    conf = prob.max(axis=1)
    correct = pred == y
    ece = 0.0
    bins = np.minimum((conf * 10).astype(int), 9)
    for b in range(10):
        ix = bins == b
        if ix.any():
            ece += ix.mean() * abs(correct[ix].mean() - conf[ix].mean())
    out['ece'] = float(ece)
    try:
        auc = roc_auc_score(y, prob[:, 1]) if len(labels) == 2 else roc_auc_score(y, prob, multi_class='ovr', average='macro', labels=labels)
        out['auroc'] = float(auc)
    except ValueError:
        out['auroc'] = None
    return out

def fit_once(name, params, X, y, Xtest, seed, variant='full', corruptions=False):
    start = time.perf_counter()
    grow = np.arange(len(y))
    val = None
    if name == 'ASCC' and variant != 'no_pruning':
        if np.bincount(y).min() >= 2 and int(np.ceil(len(y) * 0.2)) >= len(np.unique(y)):
            grow, val = train_test_split(grow, test_size=0.2, stratify=y, random_state=seed)
    imp = SimpleImputer(strategy='median', keep_empty_features=True)
    scaler = StandardScaler()
    A = scaler.fit_transform(imp.fit_transform(X[grow]))
    m = model(name, params, variant)
    m.fit(A, y[grow])
    audit = {}
    if name == 'ASCC':
        before = m.audit()
        if val is not None and variant not in ['no_pruning_same_growth', 'hard_route_no_pruning_same_growth']:
            V = scaler.transform(imp.transform(X[val]))
            m.prune_with_validation(V, y[val], tolerance=0.0)
        audit = m.audit()
        audit['nodes_before_pruning'] = before['nodes']
    fit_time = time.perf_counter() - start
    start = time.perf_counter()
    T = scaler.transform(imp.transform(Xtest))
    raw = m.predict_proba(T)
    prob = np.zeros((len(T), len(np.unique(y))))
    prob[:, m.classes_.astype(int)] = raw
    predict_time = time.perf_counter() - start
    assert np.isfinite(prob).all() and np.min(prob) >= -1e-14
    assert np.max(abs(prob.sum(axis=1) - 1)) < 1e-10
    if name == 'ASCC':
        structure = {k: int(audit[k]) for k in ['nodes', 'leaves', 'max_depth']}
        for k in ['max_conservation_residual', 'max_node_conservation_residual', 'max_global_conservation_residual', 'leaf_total_current_error']:
            assert audit[k] < 1e-10, (name, k, audit[k])
        selected = np.flatnonzero(m.feature_importances_ > 0).tolist()
        top = np.argsort(-m.get_feature_conductance(), kind='stable')[:16].tolist()
    elif name == 'C4.5-J48':
        structure = m.structure()
        selected = []
        top = []
    else:
        raise ValueError('Only ASCC and J48 use this shared adapter')
    details = dict(fit_seconds=fit_time, predict_seconds=predict_time, **structure, selected_features=selected, top_conductance_features=top, audit=audit, growth_n=len(grow), pruning_n=0 if val is None else len(val))
    if variant in ['no_pruning_same_growth', 'hard_route_no_pruning_same_growth']:
        details['growth_indices_local'] = grow.tolist()
        details['validation_indices_local'] = [] if val is None else val.tolist()
        details['validation_holdout_n'] = 0 if val is None else len(val)
        details['pruning_n'] = 0
    if corruptions:
        curves = []
        noise_scale = np.std(X, axis=0)
        noise_scale[np.ptp(X, axis=0) == 0] = 0.0
        details['noise_scale_sha256'] = hashlib.sha256(np.ascontiguousarray(noise_scale).tobytes()).hexdigest()
        details['corruption_seed'] = int(seed + 909)
        details['noise_design'] = 'common outer-training population SD; identical raw perturbations for every method'
        for kind in ['missing', 'gaussian_noise']:
            for level in [0.0, 0.05, 0.1, 0.3] if kind == 'missing' else [0.0, 0.1, 0.3, 0.5]:
                rng = np.random.default_rng(seed + 909)
                C = Xtest.copy()
                if kind == 'missing':
                    C[rng.random(C.shape) < level] = np.nan
                else:
                    C += rng.standard_normal(C.shape) * noise_scale * level
                ct = scaler.transform(imp.transform(C))
                cp = m.predict_proba(ct)
                aligned = np.zeros_like(prob)
                aligned[:, m.classes_.astype(int)] = cp
                curves.append(dict(kind=kind, level=level, probabilities=aligned.tolist()))
        details['corruption_predictions'] = curves
    return (prob, details)

def splitfile(meta, X, y):
    out = []
    for repeat, seed in enumerate(SEEDS):
        outer = StratifiedKFold(5, shuffle=True, random_state=seed)
        for fold, (tr, te) in enumerate(outer.split(X, y)):
            assert not set(tr) & set(te)
            inner = []
            for a, b in StratifiedKFold(3, shuffle=True, random_state=seed + fold + 100).split(X[tr], y[tr]):
                inner.append(dict(train=tr[a].tolist(), validation=tr[b].tolist()))
            out.append(dict(repeat=repeat, seed=seed, fold=fold, train=tr.tolist(), test=te.tolist(), inner=inner))
    dump(ROOT / 'results/splits' / f"{meta['dataset']}.json", out)
    return out
VARIANTS = ['no_energy', 'node_local', 'fixed_conductance', 'hard_route', 'no_complexity', 'no_pruning']
