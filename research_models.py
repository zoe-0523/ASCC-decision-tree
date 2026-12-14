"""Research adapters; original ASCC equations are unchanged.

FastASCC caches sorted columns and evaluates the original hard screening
in NumPy batches. WekaC45 calls the actual Weka 3.8.6 J48 implementation.
"""
from pathlib import Path
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from ascc_dt import ASCCClassifier


class FastASCC(ASCCClassifier):
    def _fit_preprocessing(self, X):
        if np.isfinite(X).all():
            # Exact original arithmetic, batched for the complete numeric data.
            ordered=np.sort(X,axis=0)
            n=len(X)
            self.feature_medians_=ordered[(n-1)//2]/2+ordered[n//2]/2
            if self.standardize:
                ref=np.max(np.abs(X),axis=0);ref[ref==0]=1.
                small=X/ref;center=small.mean(axis=0);scale=small.std(axis=0);scale[scale==0]=1.
                self._feature_reference_=ref;self._feature_center_scaled_=center;self._feature_scale_scaled_=scale
                self.feature_mean_=center*ref;self.feature_scale_=scale*ref
                Z=(small-center)/scale
            else:
                self._feature_reference_=np.ones(X.shape[1]);self._feature_center_scaled_=np.zeros(X.shape[1]);self._feature_scale_scaled_=np.ones(X.shape[1])
                self.feature_mean_=np.zeros(X.shape[1]);self.feature_scale_=np.ones(X.shape[1]);Z=X.copy()
        else:
            Z = super()._fit_preprocessing(X)
        self._screen_X = Z
        self._screen_order = np.argsort(Z, axis=0, kind='stable')
        sorted_z=np.take_along_axis(Z,self._screen_order,axis=0)
        self._screen_thresholds = []
        self._screen_positions = []
        for j in range(Z.shape[1]):
            v=sorted_z[:,j]
            unique=v[np.r_[True,v[1:]!=v[:-1]]]
            t=unique[:-1]/2+unique[1:]/2
            if len(t)>self.max_thresholds:
                pos=np.linspace(0,len(t)-1,self.max_thresholds).round().astype(int)
                t=t[np.unique(pos)]
            self._screen_thresholds.append(t)
            self._screen_positions.append(np.searchsorted(v,t,side='left'))
        return Z

    def _column(self, v):
        if not hasattr(self, '_screen_X') or v.ndim != 1:
            return None
        Z = self._screen_X
        delta = v.ctypes.data - Z.ctypes.data
        if v.shape[0] == Z.shape[0] and v.strides[0] == Z.strides[0] and delta % Z.strides[1] == 0:
            j = delta // Z.strides[1]
            if 0 <= j < Z.shape[1]:
                return j
        return None

    def _thresholds(self, v):
        j = self._column(v)
        return self._screen_thresholds[j] if j is not None else super()._thresholds(v)

    def _all_hard_splits(self, y, weights):
        n, p = self._screen_X.shape
        parent = self._impurity(y, weights)
        current = float(weights.sum())
        best_g = np.full(p, -np.inf)
        best_t = np.full(p, np.nan)
        if parent <= 0:
            return best_t, best_g
        for start in range(0, p, 128):
            end = min(start + 128, p)
            width = end-start
            lens = [len(t) for t in self._screen_thresholds[start:end]]
            m = max(lens, default=0)
            if not m:
                continue
            pos = np.zeros((m, width), dtype=int)
            ok = np.zeros((m, width), dtype=bool)
            for j, length in enumerate(lens):
                pos[:length, j] = self._screen_positions[start+j]
                ok[:length, j] = True
            order = self._screen_order[:, start:end]
            w = weights[order]
            labels = y[order]
            prefix = np.vstack([np.zeros((1, width)), np.cumsum(w, axis=0)])
            left = np.take_along_axis(prefix, pos, axis=0)
            right = np.maximum(current-left, 0)
            valid = ok & self._valid_masses(left, right)
            lc = np.empty((m, width, len(self.classes_)))
            rc = np.empty_like(lc)
            for c in range(len(self.classes_)):
                cum = np.vstack([np.zeros((1, width)), np.cumsum(w*(labels == c), axis=0)])
                lc[:, :, c] = np.take_along_axis(cum, pos, axis=0)
                rc[:, :, c] = np.maximum(cum[-1]-lc[:, :, c], 0)
            li = self._class_impurity(lc.reshape(-1, len(self.classes_)), left.ravel()).reshape(m,width)
            ri = self._class_impurity(rc.reshape(-1, len(self.classes_)), right.ravel()).reshape(m,width)
            gain = np.clip((parent-(left*li+right*ri)/current)/parent, 0, 1)
            gain[~valid] = -np.inf
            ix = np.argmax(gain, axis=0)
            best_g[start:end] = gain[ix, np.arange(width)]
            for j, length in enumerate(lens):
                if length and np.isfinite(best_g[start+j]):
                    best_t[start+j] = self._screen_thresholds[start+j][ix[j]]
        return best_t, best_g

    def _grow_node(self, X, y, indices, weights, depth, inherited):
        # Original recursion consumes each cache before its children replace it.
        current = float(weights.sum())
        slack = 64*np.finfo(float).eps*self.n_training_samples_
        can_search = (depth < self.max_depth and current >= self.min_node_current
                      and current*self.n_training_samples_+slack >= self.min_samples_split
                      and np.count_nonzero(weights > self.weight_cutoff) >= self.min_samples_split
                      and current+slack/self.n_training_samples_ >= 2*self._leaf_current_min_
                      and self._impurity(y, weights) > 0)
        if can_search:
            self._hard_t, self._hard_g = self._all_hard_splits(y, weights)
        return super()._grow_node(X, y, indices, weights, depth, inherited)

    def _best_hard_split(self, values, y, weights):
        j = self._column(values)
        if j is None:
            return super()._best_hard_split(values, y, weights)
        self.fit_stats_['hard_threshold_evaluations'] += len(self._screen_thresholds[j])
        t, g = self._hard_t[j], self._hard_g[j]
        return (float(t), float(g)) if np.isfinite(g) else (None, -np.inf)


class NodeLocalASCC(FastASCC):
    """Remove inherited conductance; retain node-local gain screening."""
    def _grow_node(self, X, y, indices, weights, depth, inherited):
        return super()._grow_node(X, y, indices, weights, depth, np.ones_like(inherited))


class HardASCC(FastASCC):
    """Exact hard routing in BOTH training and prediction."""
    def _route_probability(self, values, threshold, b_left, b_right):
        return (values < threshold).astype(float)




def start_weka():
    import jpype
    if not jpype.isJVMStarted():
        jars = sorted(str(x) for x in Path(__file__).parent.glob('*.jar'))
        jpype.startJVM('-Xms64m', '-Xmx768m', '-Djava.awt.headless=true', classpath=jars)
    return jpype


class WekaC45(ClassifierMixin, BaseEstimator):
    """Actual J48/C4.5, default MDL correction, pruning and subtree raising."""
    def __init__(self, confidence_factor=0.25, min_samples_leaf=2):
        self.confidence_factor = confidence_factor
        self.min_samples_leaf = min_samples_leaf

    def _instances(self, X, y=None):
        jp = start_weka()
        Instances = jp.JClass('weka.core.Instances')
        Dense = jp.JClass('weka.core.DenseInstance')
        if not hasattr(self, 'header_'):
            ArrayList = jp.JClass('java.util.ArrayList')
            Attribute = jp.JClass('weka.core.Attribute')
            attrs = ArrayList()
            for j in range(X.shape[1]):
                attrs.add(Attribute('f'+str(j)))
            names = ArrayList()
            for c in range(len(self.classes_)):
                names.add(str(c))
            attrs.add(Attribute('class', names))
            self.header_ = Instances('research', attrs, 0)
            self.header_.setClassIndex(X.shape[1])
        data = Instances(self.header_, len(X))
        rows = np.column_stack([X, np.full(len(X), np.nan) if y is None else y])
        for row in rows:
            data.add(Dense(1.0, jp.JArray(jp.JDouble)(row)))
        return data

    def fit(self, X, y):
        self.classes_, encoded = np.unique(y, return_inverse=True)
        self.n_features_in_ = X.shape[1]
        if hasattr(self, 'header_'):
            del self.header_
        data = self._instances(X, encoded)
        self.model_ = start_weka().JClass('weka.classifiers.trees.J48')()
        self.model_.setConfidenceFactor(self.confidence_factor)
        self.model_.setMinNumObj(self.min_samples_leaf)
        self.model_.buildClassifier(data)
        return self

    def predict_proba(self, X):
        data = self._instances(X)
        return np.array([list(self.model_.distributionForInstance(data.instance(i))) for i in range(len(X))])

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]

    def structure(self):
        text = str(self.model_)
        depths = []
        for line in text.splitlines():
            if '<=' in line or ' > ' in line:
                depths.append(line.count('|')+1)
        return dict(nodes=int(self.model_.measureTreeSize()), leaves=int(self.model_.measureNumLeaves()), max_depth=max(depths, default=0))
