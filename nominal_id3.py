"""Multiway information-gain ID3 with training-only three-quantile bins."""
from pathlib import Path
import argparse, hashlib, json, time
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

class CategoricalID3:
    """No CART dependency; nominal attributes split into all observed branches.

    Information gain; first-feature tie rule; used attributes removed per path.
    Explicit common depth and minimum-child-size constraints; no postpruning.
    Unseen categories fall back to that node's empirical class distribution.
    """

    def __init__(self, max_depth=3, min_samples_leaf=1):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)
        assert X.ndim == 2 and len(X) == len(y) and (len(y) > 0)
        assert np.isin(X, [0, 1, 2]).all()
        self.classes_, self.y_ = np.unique(y, return_inverse=True)
        self.X_ = X.astype(np.int32)
        self.k_ = len(self.classes_)
        self.p_ = X.shape[1]
        self.root_ = self._grow(np.arange(len(y)), np.ones(self.p_, bool), 0)
        del self.X_, self.y_
        return self

    def _grow(self, idx, available, depth):
        y = self.y_[idx]
        count = np.bincount(y, minlength=self.k_)
        node = dict(prob=count / count.sum(), depth=depth, n=len(idx), feature=None, children={})
        if depth >= self.max_depth or np.count_nonzero(count) <= 1 or (not available.any()):
            return node
        X = self.X_[idx]
        codes = X * self.k_ + y[:, None] + np.arange(self.p_, dtype=np.int64) * (3 * self.k_)
        C = np.bincount(codes.ravel(), minlength=self.p_ * 3 * self.k_).reshape(self.p_, 3, self.k_)
        support = C.sum(2)
        eligible = available & ((support > 0).sum(1) >= 2) & np.all((support == 0) | (support >= self.min_samples_leaf), axis=1)
        if not eligible.any():
            return node
        logs = np.zeros_like(C, dtype=float)
        np.log2(np.divide(C, support[:, :, None], out=np.ones_like(C, dtype=float), where=C > 0), out=logs, where=C > 0)
        child_entropy = -(C * logs).sum((1, 2)) / len(idx)
        pp = count[count > 0] / len(idx)
        parent = -(pp * np.log2(pp)).sum()
        gain = np.where(eligible, parent - child_entropy, -np.inf)
        j = int(np.argmax(gain))
        node['feature'] = j
        node['gain'] = float(gain[j])
        left = available.copy()
        left[j] = False
        for category in np.unique(X[:, j]):
            node['children'][int(category)] = self._grow(idx[X[:, j] == category], left, depth + 1)
        return node

    def predict_proba(self, X):

        def one(x):
            node = self.root_
            while node['feature'] is not None:
                child = node['children'].get(int(x[node['feature']]))
                if child is None:
                    break
                node = child
            return node['prob']
        return np.asarray([one(x) for x in np.asarray(X)])

    def structure(self):
        stack = [self.root_]
        nodes = leaves = depth = 0
        features = set()
        while stack:
            node = stack.pop()
            nodes += 1
            depth = max(depth, node['depth'])
            if node['feature'] is None:
                leaves += 1
            else:
                features.add(node['feature'])
                stack.extend(node['children'].values())
        return dict(nodes=nodes, leaves=leaves, max_depth=depth, selected_features=sorted(features))

def discretize(X, edges):
    return (X > edges[0]).astype(np.int8) + (X > edges[1]).astype(np.int8)

def fit_once(params, X, y, T):
    start = time.perf_counter()
    imp = SimpleImputer(strategy='median', keep_empty_features=True)
    scale = StandardScaler()
    A = scale.fit_transform(imp.fit_transform(X))
    edges = np.quantile(A, [1 / 3, 2 / 3], axis=0, method='linear')
    m = CategoricalID3(**params).fit(discretize(A, edges), y)
    fit_seconds = time.perf_counter() - start
    start = time.perf_counter()
    B = scale.transform(imp.transform(T))
    prob = m.predict_proba(discretize(B, edges))
    predict_seconds = time.perf_counter() - start
    assert np.isfinite(prob).all() and abs(prob.sum(1) - 1).max() < 1e-12
    return (prob, dict(fit_seconds=fit_seconds, predict_seconds=predict_seconds, **m.structure(), discretizer='training-fitted linear quantiles 1/3 and 2/3; three nominal bins', discretizer_sha256=hashlib.sha256(np.ascontiguousarray(edges).tobytes()).hexdigest()))
