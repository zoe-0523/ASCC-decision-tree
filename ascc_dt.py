"""ASCC-DT-G 0.2.0: deterministic, auditable soft decision trees.

Electrical quantities are software proxies. Equal branch conductances imply
energy = (1 + branch imbalance) / 2; the redundant energy penalty is OFF by
default. Estimator docstrings describe the statistical and regularization rules.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from numbers import Integral, Real
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.exceptions import NotFittedError
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score
from sklearn.utils.multiclass import check_classification_targets

__version__ = "0.2.0"
__all__ = ["ASCCDecisionTree", "ASCCClassifier", "ASCCRegressor"]
Array = np.ndarray


@dataclass
class _Node:
    depth: int
    indices: Array
    weights: Array
    current: float
    impurity: float
    leaf_prediction: float | int
    leaf_probability: Array | None = None
    feature_index: int | None = None
    threshold: float | None = None
    score: float = float("-inf")
    gain: float = 0.0
    normalized_gain: float = 0.0
    energy: float = 0.0
    balance_penalty: float = 0.0
    route_entropy: float = 0.0
    left_current: float = 0.0
    right_current: float = 0.0
    branch_conductance_left: float = 1.0
    branch_conductance_right: float = 1.0
    selected_features: Array = field(default_factory=lambda: np.empty(0, dtype=int))
    feature_scores: Array | None = None
    feature_conductances: Array | None = None
    stop_reason: str | None = None
    left: _Node | None = None
    right: _Node | None = None

    @property
    def is_leaf(self) -> bool:
        return self.feature_index is None


class ASCCDecisionTree(BaseEstimator):
    """Soft tree with inherited feature-conductance screening.

    min_samples_leaf and min_samples_split refer to ROOT-EQUIVALENT sample
    mass: node current * number of positive-weight training rows. This is an
    additive soft analogue of sample count, not a count of nonzero paths.

    Split and screening gains are fractional impurity reductions, without a
    second division by node current. Regression targets are standardized
    internally and predictions are transformed back to their original units.

    conductance_min/max bound FINAL mean-one feature conductances and must
    contain 1. branch_conductance accepts a positive scalar or (left, right).
    random_state is retained for API compatibility; training is deterministic.
    """

    def __init__(
        self, task="classification", candidate_k=16, max_depth=5,
        min_samples_split=4, min_samples_leaf=2, min_node_current=1e-6,
        min_child_current=1e-5, min_gain=1e-10, beta=5.0,
        energy_weight=0.0, balance_weight=0.01, complexity_weight=0.001,
        feature_cost_weight=0.0, feature_costs=None, conductance_lr=0.10,
        conductance_l1=0.01, conductance_min=1e-6, conductance_max=1e6,
        branch_conductance=1.0, max_thresholds=64, standardize=True,
        criterion=None, epsilon=1e-12, weight_cutoff=1e-15, random_state=0,
    ):
        # Preserve constructor objects unchanged for sklearn.clone.
        params = locals().copy()
        params.pop("self")
        for name, value in params.items():
            setattr(self, name, value)

    def __sklearn_is_fitted__(self):
        return getattr(self, "_is_fitted", False)

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        return tags

    def _validate_hyperparameters(self):
        if self.task not in {"classification", "regression"}:
            raise ValueError("task must be 'classification' or 'regression'")
        for name, minimum in [("max_depth", 0), ("min_samples_split", 2),
                              ("min_samples_leaf", 1), ("max_thresholds", 1)]:
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if self.candidate_k is not None:
            if isinstance(self.candidate_k, (bool, np.bool_)) or not isinstance(self.candidate_k, Integral) or self.candidate_k < 1:
                raise ValueError("candidate_k must be a positive integer or None")
        nonnegative = ["min_node_current", "min_child_current", "min_gain",
                       "energy_weight", "balance_weight", "complexity_weight",
                       "feature_cost_weight", "conductance_lr", "conductance_l1", "weight_cutoff"]
        for name in nonnegative + ["beta", "epsilon", "conductance_min", "conductance_max"]:
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not np.isfinite(value):
                raise ValueError(f"{name} must be a finite real number")
            if value < 0 or (name not in nonnegative and value == 0):
                raise ValueError(f"{name} is outside its valid nonnegative/positive range")
        if self.min_node_current > 1 or self.min_child_current > 1 or self.weight_cutoff >= 1 or self.epsilon >= 1:
            raise ValueError("current thresholds must be <= 1; weight_cutoff and epsilon must be < 1")
        if not self.conductance_min <= 1 <= self.conductance_max:
            raise ValueError("final mean-one conductance bounds must satisfy 0 < min <= 1 <= max")
        if not isinstance(self.standardize, (bool, np.bool_)):
            raise ValueError("standardize must be boolean")
        if self.random_state is not None and (isinstance(self.random_state, (bool, np.bool_)) or not isinstance(self.random_state, Integral)):
            raise ValueError("random_state must be an integer or None")
        if np.iscomplexobj(self.branch_conductance):
            raise ValueError("complex conductances are not supported")
        branch = np.asarray(self.branch_conductance, dtype=float)
        if branch.ndim == 0:
            branch = np.repeat(branch, 2)
        if branch.shape != (2,) or np.any(~np.isfinite(branch)) or np.any(branch <= 0):
            raise ValueError("branch_conductance must be a positive scalar or a positive (left, right) pair")
        self._branch_conductances_ = branch.copy()
        inv_log = -np.log(branch)
        resistance = np.exp(inv_log - inv_log.max())
        self._resistance_ratios_ = resistance / resistance.sum()
        self.criterion_ = self.criterion or ("entropy" if self.task == "classification" else "variance")
        valid = {"entropy", "gini"} if self.task == "classification" else {"variance"}
        if self.criterion_ not in valid:
            raise ValueError(f"criterion must be one of {sorted(valid)}")

    @staticmethod
    def _validate_X(X):
        raw = np.asarray(X)
        if np.iscomplexobj(raw):
            raise ValueError("complex features are not supported")
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("X must be a non-empty two-dimensional numeric array")
        return X

    @staticmethod
    def _validate_y(y, n):
        y = np.asarray(y)
        if y.ndim != 1 or len(y) != n:
            raise ValueError("y must be one-dimensional with len(y) == len(X)")
        return y

    @staticmethod
    def _sample_weights(sample_weight, n):
        if sample_weight is not None and np.iscomplexobj(sample_weight):
            raise ValueError("complex sample weights are not supported")
        w = np.ones(n, dtype=float) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        if w.shape != (n,) or np.any(~np.isfinite(w)) or np.any(w < 0):
            raise ValueError("sample_weight must have len(X) finite, non-negative entries")
        largest = float(w.max())
        if largest <= 0:
            raise ValueError("sample_weight must contain positive total mass")
        # Avoid overflow in sum(w), and permit arbitrarily small positive scales.
        scaled = w / largest
        return scaled / scaled.sum()

    def fit(self, X, y, sample_weight=None):
        """Fit from training data only; a failed refit leaves the model unfitted."""
        self._is_fitted = False
        self._validate_hyperparameters()
        X = self._validate_X(X)
        y = self._validate_y(y, len(X))
        w = self._sample_weights(sample_weight, len(X))
        keep = w > 0
        X, y, w = X[keep], y[keep], w[keep]
        self.n_features_in_ = X.shape[1]
        self.n_training_samples_ = len(X)
        self._leaf_current_min_ = max(float(self.min_child_current), self.min_samples_leaf / len(X))
        if self.task == "classification":
            if y.dtype.kind in "biufc" and (np.iscomplexobj(y) or np.any(~np.isfinite(y))):
                raise ValueError("classification labels must be finite discrete values")
            check_classification_targets(y)
            self.classes_, encoded = np.unique(y, return_inverse=True)
            work_y = encoded.astype(int)
            self._target_offset_, self._target_scale_ = 0.0, 1.0
        else:
            if np.iscomplexobj(y):
                raise ValueError("complex regression targets are not supported")
            y = np.asarray(y, dtype=float)
            if np.any(~np.isfinite(y)):
                raise ValueError("regression targets must be finite")
            self.classes_ = None
            reference = max(float(np.max(np.abs(y))), np.finfo(float).tiny)
            scaled = y / reference
            center = float(np.sum(w * scaled))
            spread = float(np.sqrt(np.sum(w * (scaled - center) ** 2)))
            self._target_offset_ = center * reference
            self._target_scale_ = spread * reference if spread > 0 else 1.0
            work_y = (scaled - center) / spread if spread > 0 else np.zeros(len(y))
        if self.feature_costs is not None and np.iscomplexobj(self.feature_costs):
            raise ValueError("complex feature costs are not supported")
        costs = np.zeros(self.n_features_in_) if self.feature_costs is None else np.asarray(self.feature_costs, dtype=float)
        if costs.shape != (self.n_features_in_,) or np.any(~np.isfinite(costs)) or np.any(costs < 0):
            raise ValueError("feature_costs must be a finite non-negative vector of length n_features")
        self._feature_costs_norm_ = costs / costs.max() if costs.max() > 0 else costs.copy()
        prepared = self._fit_preprocessing(X)
        if np.any(~np.isfinite(prepared)):
            raise ValueError("training feature magnitudes exceed numeric range")
        self.fit_stats_ = {key: 0 for key in ["candidate_evaluations", "soft_feature_evaluations", "hard_threshold_evaluations", "soft_threshold_evaluations"]}
        self.fit_stats_.update(max_conservation_residual=0.0, max_node_conservation_residual=0.0)
        self.feature_conductance_history_ = []
        self.root_ = self._grow_node(prepared, work_y, np.arange(len(X)), w, 0, np.ones(self.n_features_in_))
        self._is_fitted = True
        self._refresh_audit_stats()
        self.training_stop_reasons_ = deepcopy(self.fit_stats_["stop_reasons"])
        return self

    def _fit_preprocessing(self, X):
        self.feature_medians_ = np.zeros(X.shape[1])
        filled = X.copy()
        for j in range(X.shape[1]):
            finite = X[np.isfinite(X[:, j]), j]
            ordered = np.sort(finite)
            n = len(ordered)
            self.feature_medians_[j] = (ordered[(n-1)//2] / 2 + ordered[n//2] / 2) if n else 0.0
            filled[~np.isfinite(filled[:, j]), j] = self.feature_medians_[j]
        if self.standardize:
            reference = np.max(np.abs(filled), axis=0)
            reference[reference == 0] = 1.0
            small = filled / reference
            mean = small.mean(axis=0)
            scale = small.std(axis=0)
            scale[scale == 0] = 1.0
            self._feature_reference_ = reference
            self._feature_center_scaled_ = mean
            self._feature_scale_scaled_ = scale
            self.feature_mean_, self.feature_scale_ = mean * reference, scale * reference
            return (small - mean) / scale
        self._feature_reference_ = np.ones(X.shape[1])
        self._feature_center_scaled_ = np.zeros(X.shape[1])
        self._feature_scale_scaled_ = np.ones(X.shape[1])
        self.feature_mean_, self.feature_scale_ = np.zeros(X.shape[1]), np.ones(X.shape[1])
        return filled

    def _prepare_predict_X(self, X):
        X = self._validate_X(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError("X has a different number of features than the fitted model")
        filled = np.where(np.isfinite(X), X, self.feature_medians_)
        with np.errstate(over="ignore"):
            out = (filled / self._feature_reference_ - self._feature_center_scaled_) / self._feature_scale_scaled_
        if np.any(~np.isfinite(out)):
            raise ValueError("feature magnitudes exceed the fitted numeric scale")
        return out

    def _project_conductance(self, values):
        """Multiplicative projection onto final bounds AND mean == 1."""
        lo, hi = float(self.conductance_min), float(self.conductance_max)
        if lo == 1 or hi == 1:
            return np.ones_like(values)
        if np.any(~np.isfinite(values)):
            raise ValueError("conductance update overflowed; reduce conductance_lr or penalties")
        log_v = np.log(np.clip(values, lo, hi))
        log_lo, log_hi = np.log(lo), np.log(hi)
        left, right = float(log_v.min() - log_hi), float(log_v.max() - log_lo)
        for _ in range(100):
            mid = left + (right - left) / 2
            log_g = np.clip(log_v - mid, log_lo, log_hi)
            largest = float(log_g.max())
            log_mean = largest + np.log(np.exp(log_g - largest).mean())
            if abs(log_mean) <= 2e-14:
                return np.clip(np.exp(log_g), lo, hi)
            if log_mean > 0:
                left = mid
            else:
                right = mid
        return np.clip(np.exp(np.clip(log_v - (left + (right-left)/2), log_lo, log_hi)), lo, hi)

    def _grow_node(self, X, y, indices, weights, depth, inherited):
        current = float(weights.sum())
        impurity = self._impurity(y, weights)
        prediction, probability = self._leaf_value(y, weights)
        node = _Node(depth, indices, weights.copy(), current, impurity, prediction, probability)
        equivalent = current * self.n_training_samples_
        slack = 64 * np.finfo(float).eps * self.n_training_samples_
        if depth >= self.max_depth:
            node.stop_reason = "max_depth"
        elif current < self.min_node_current:
            node.stop_reason = "min_node_current"
        elif equivalent + slack < self.min_samples_split or np.count_nonzero(weights > self.weight_cutoff) < self.min_samples_split:
            node.stop_reason = "min_samples_split"
        elif current + slack / self.n_training_samples_ < 2 * self._leaf_current_min_:
            node.stop_reason = "min_samples_leaf"
        elif impurity <= 0:
            node.stop_reason = "pure"
        if node.stop_reason:
            return node
        gains = np.full(self.n_features_in_, -np.inf)
        for j in range(self.n_features_in_):
            _, gains[j] = self._best_hard_split(X[:, j], y, weights)
            self.fit_stats_["candidate_evaluations"] += 1
        eligible = np.flatnonzero(np.isfinite(gains))
        if not len(eligible):
            node.stop_reason = "no_valid_threshold"
            return node
        scores = np.where(np.isfinite(gains), gains, 0.0) - self.feature_cost_weight * self._feature_costs_norm_
        g = self._project_conductance(inherited + self.conductance_lr * (scores - self.conductance_l1))
        node.feature_scores, node.feature_conductances = scores.copy(), g.copy()
        self.feature_conductance_history_.append(g.copy())
        order = eligible[np.argsort(-g[eligible], kind="stable")]
        selected = order if self.candidate_k is None else order[:self.candidate_k]
        node.selected_features = selected.copy()
        best = None
        b_left, b_right = self._branch_conductances_
        for j in selected:
            self.fit_stats_["soft_feature_evaluations"] += 1
            threshold, info = self._best_soft_split(X[:, j], y, weights, b_left, b_right, depth)
            if threshold is not None and (best is None or info["score"] > best["score"]):
                best = dict(info, feature=int(j), threshold=float(threshold))
        if best is None or best["score"] <= self.min_gain:
            node.stop_reason = "no_valid_gain"
            return node
        node.feature_index, node.threshold = best["feature"], best["threshold"]
        for key in ["score", "gain", "normalized_gain", "energy", "balance_penalty", "left_current", "right_current", "route_entropy"]:
            setattr(node, key, float(best[key]))
        node.branch_conductance_left, node.branch_conductance_right = float(b_left), float(b_right)
        q_left = best["q_left"]
        left_w, right_w = weights * q_left, weights * (1.0 - q_left)
        residual = float(np.max(np.abs(weights - left_w - right_w)))
        node_residual = abs(current - float(left_w.sum()) - float(right_w.sum()))
        self.fit_stats_["max_conservation_residual"] = max(self.fit_stats_["max_conservation_residual"], residual)
        self.fit_stats_["max_node_conservation_residual"] = max(self.fit_stats_["max_node_conservation_residual"], node_residual)
        node.left = self._grow_node(X, y, indices, left_w, depth + 1, g)
        node.right = self._grow_node(X, y, indices, right_w, depth + 1, g)
        return node

    def _thresholds(self, values):
        unique = np.unique(values)
        if len(unique) < 2:
            return np.empty(0)
        thresholds = unique[:-1] / 2 + unique[1:] / 2
        if len(thresholds) > self.max_thresholds:
            pos = np.linspace(0, len(thresholds) - 1, self.max_thresholds).round().astype(int)
            thresholds = thresholds[np.unique(pos)]
        return thresholds

    def _valid_masses(self, left, right):
        slack = 64 * np.finfo(float).eps
        return (left + slack >= self._leaf_current_min_) & (right + slack >= self._leaf_current_min_)

    def _class_impurity(self, counts, currents):
        probabilities = np.divide(counts, currents[:, None], out=np.zeros_like(counts), where=currents[:, None] > 0)
        probabilities = np.clip(probabilities, 0, 1)
        if self.criterion_ == "gini":
            return np.maximum(1 - np.sum(probabilities ** 2, axis=1), 0)
        logs = np.log(np.maximum(probabilities, np.finfo(float).tiny))
        return -np.sum(probabilities * logs, axis=1)

    def _impurity(self, y, weights):
        current = float(weights.sum())
        if current <= 0:
            return 0.0
        if self.task == "regression":
            mean = float(np.sum(weights * y) / current)
            return float(np.sum(weights * (y - mean) ** 2) / current)
        counts = np.bincount(y, weights=weights, minlength=len(self.classes_))
        return float(self._class_impurity(counts[None, :], np.array([current]))[0])

    def _leaf_value(self, y, weights):
        current = float(weights.sum())
        if self.task == "regression":
            return float(np.sum(weights * y) / current), None
        counts = np.bincount(y, weights=weights, minlength=len(self.classes_))
        probabilities = counts / current
        return int(np.argmax(probabilities)), probabilities

    @staticmethod
    def _variance_from_moments(first, second, mass):
        mean = np.divide(first, mass, out=np.zeros_like(first), where=mass > 0)
        return np.maximum(np.divide(second, mass, out=np.zeros_like(second), where=mass > 0) - mean ** 2, 0)

    def _best_hard_split(self, values, y, weights):
        thresholds = self._thresholds(values)
        self.fit_stats_["hard_threshold_evaluations"] += len(thresholds)
        if not len(thresholds):
            return None, -np.inf
        order = np.argsort(values, kind="stable")
        v, w, ys = values[order], weights[order], y[order]
        positions = np.searchsorted(v, thresholds, side="left")
        prefix = np.r_[0.0, np.cumsum(w)]
        current = float(weights.sum())
        left, right = prefix[positions], np.maximum(current - prefix[positions], 0)
        valid = self._valid_masses(left, right)
        parent = self._impurity(y, weights)
        if parent <= 0 or not valid.any():
            return None, -np.inf
        if self.task == "classification":
            indicators = np.eye(len(self.classes_))[ys]
            counts = np.vstack([np.zeros(len(self.classes_)), np.cumsum(w[:, None] * indicators, axis=0)])
            lc, rc = counts[positions], np.maximum(counts[-1] - counts[positions], 0)
            li, ri = self._class_impurity(lc, left), self._class_impurity(rc, right)
        else:
            first = np.r_[0.0, np.cumsum(w * ys)]
            second = np.r_[0.0, np.cumsum(w * ys ** 2)]
            li = self._variance_from_moments(first[positions], second[positions], left)
            ri = self._variance_from_moments(first[-1] - first[positions], second[-1] - second[positions], right)
        child = (left * li + right * ri) / current
        gains = np.clip((parent - child) / parent, 0, 1)
        gains[~valid] = -np.inf
        i = int(np.argmax(gains))
        return float(thresholds[i]), float(gains[i])

    def _best_soft_split(self, values, y, weights, b_left, b_right, depth):
        thresholds = self._thresholds(values)
        self.fit_stats_["soft_threshold_evaluations"] += len(thresholds)
        if not len(thresholds):
            return None, {}
        current, parent = float(weights.sum()), self._impurity(y, weights)
        best = None
        # Limit temporary route matrices to n_rows * 16 entries per chunk.
        for start in range(0, len(thresholds), 16):
            ts = thresholds[start:start + 16]
            q = self._route_probability(values[:, None], ts[None, :], b_left, b_right)
            lw, rw = weights[:, None] * q, weights[:, None] * (1.0 - q)
            left, right = lw.sum(axis=0), rw.sum(axis=0)
            valid = self._valid_masses(left, right)
            if not valid.any():
                continue
            if self.task == "classification":
                indicators = np.eye(len(self.classes_))[y]
                li = self._class_impurity(lw.T @ indicators, left)
                ri = self._class_impurity(rw.T @ indicators, right)
            else:
                li = self._variance_from_moments(lw.T @ y, lw.T @ (y ** 2), left)
                ri = self._variance_from_moments(rw.T @ y, rw.T @ (y ** 2), right)
            child = (left * li + right * ri) / current
            gain = np.maximum(parent - child, 0)
            fractional_gain = np.clip(gain / parent, 0, 1)
            p = left / current
            balance = (2 * p - 1) ** 2
            r_left, r_right = self._resistance_ratios_
            energy = 2 * (p ** 2 * r_left + (1 - p) ** 2 * r_right)
            cost = self.complexity_weight * (1 + depth / max(self.max_depth, 1))
            scores = fractional_gain - self.energy_weight * energy - self.balance_weight * balance - cost
            scores[~valid] = -np.inf
            i = int(np.argmax(scores))
            if best is None or scores[i] > best["score"]:
                entropy = self._binary_entropy(q[:, i])
                best = {"threshold": float(ts[i]), "score": float(scores[i]), "gain": float(gain[i]),
                        "normalized_gain": float(fractional_gain[i]), "energy": float(energy[i]),
                        "balance_penalty": float(balance[i]), "left_current": float(left[i]),
                        "right_current": float(right[i]), "q_left": q[:, i].copy(),
                        "route_entropy": float(np.sum(weights * entropy) / current)}
        if best is None:
            return None, {}
        return best.pop("threshold"), best

    def _route_probability(self, values, threshold, b_left, b_right):
        with np.errstate(over="ignore"):
            z = self.beta * (threshold - values) + np.log(b_left) - np.log(b_right)
        z = np.clip(z, -60, 60)
        return 1.0 / (1.0 + np.exp(-z))

    @staticmethod
    def _binary_entropy(p):
        p = np.asarray(p, dtype=float)
        tiny = np.finfo(float).tiny
        return -p * np.log(np.maximum(p, tiny)) - (1 - p) * np.log(np.maximum(1 - p, tiny))

    def _check_fitted(self):
        if not self.__sklearn_is_fitted__():
            raise NotFittedError("fit must be called successfully before prediction or audit")

    def _predict_raw_prepared(self, X):
        """Batch traversal. No probability cutoff; all paths are conserved."""
        is_classification = self.task == "classification"
        result = np.zeros((len(X), len(self.classes_))) if is_classification else np.zeros(len(X))
        for start in range(0, len(X), 2048):
            chunk = X[start:start + 2048]
            target = result[start:start + len(chunk)]
            stack = [(self.root_, np.ones(len(chunk)))]
            while stack:
                node, path = stack.pop()
                if node.is_leaf:
                    if is_classification:
                        target += path[:, None] * node.leaf_probability
                    else:
                        target += path * node.leaf_prediction
                    continue
                q = self._route_probability(chunk[:, node.feature_index], node.threshold,
                                            node.branch_conductance_left, node.branch_conductance_right)
                stack.append((node.right, path * (1 - q)))
                stack.append((node.left, path * q))
        return result

    def _predict_proba_prepared(self, X):
        result = np.maximum(self._predict_raw_prepared(X), 0)
        return result / result.sum(axis=1, keepdims=True)

    def _predict_prepared(self, X):
        if self.task == "classification":
            return self.classes_[np.argmax(self._predict_proba_prepared(X), axis=1)]
        return self._predict_raw_prepared(X) * self._target_scale_ + self._target_offset_

    def predict(self, X):
        self._check_fitted()
        return self._predict_prepared(self._prepare_predict_X(X))

    def predict_proba(self, X):
        self._check_fitted()
        if self.task != "classification":
            raise AttributeError("predict_proba is available only for classification")
        return self._predict_proba_prepared(self._prepare_predict_X(X))

    def score(self, X, y, sample_weight=None):
        metric = accuracy_score if self.task == "classification" else r2_score
        return float(metric(y, self.predict(X), sample_weight=sample_weight))

    def _encode_labels(self, y):
        mapping = {label: i for i, label in enumerate(self.classes_)}
        try:
            return np.asarray([mapping[label] for label in y], dtype=int)
        except (KeyError, TypeError) as exc:
            raise ValueError("validation contains an unknown class label") from exc

    def _validation_loss(self, X, y):
        if self.task == "classification":
            probability = self._predict_proba_prepared(X)[np.arange(len(y)), y]
            return float(-np.log(np.maximum(probability, self.epsilon)).mean())
        return float(mean_squared_error(y, self._predict_prepared(X)))

    @staticmethod
    def _internal_nodes_bottom_up(node):
        if node.is_leaf:
            return []
        return ASCCDecisionTree._internal_nodes_bottom_up(node.left) + ASCCDecisionTree._internal_nodes_bottom_up(node.right) + [node]

    def prune_with_validation(self, X_val, y_val, tolerance=0.0):
        """Prune using an explicitly supplied validation set.

        Final loss is bounded by before_loss + tolerance; tolerance does not
        accumulate once per accepted prune. No test set is selected internally.
        """
        self._check_fitted()
        if not isinstance(tolerance, Real) or not np.isfinite(tolerance) or tolerance < 0:
            raise ValueError("tolerance must be finite and non-negative")
        X = self._prepare_predict_X(X_val)
        y = self._validate_y(y_val, len(X))
        if self.task == "classification":
            y = self._encode_labels(y)
        else:
            if np.iscomplexobj(y):
                raise ValueError("complex regression targets are not supported")
            y = y.astype(float)
            if np.any(~np.isfinite(y)):
                raise ValueError("validation regression targets must be finite")
        original = current = self._validation_loss(X, y)
        accepted = considered = 0
        for node in self._internal_nodes_bottom_up(self.root_):
            considered += 1
            old = node.feature_index, node.threshold, node.left, node.right, node.stop_reason
            node.feature_index, node.threshold, node.left, node.right = None, None, None, None
            keep = False
            try:
                after = self._validation_loss(X, y)
                keep = np.isfinite(after) and after <= min(current + tolerance, original + tolerance)
            finally:
                if not keep:
                    node.feature_index, node.threshold, node.left, node.right, node.stop_reason = old
            if keep:
                current = after
                accepted += 1
                node.stop_reason = "validation_pruned"
        self._refresh_audit_stats()
        return {"before_loss": float(original), "final_loss": float(current),
                "considered": considered, "accepted": accepted}

    def _refresh_audit_stats(self):
        stats = {key: self.fit_stats_[key] for key in ["candidate_evaluations", "soft_feature_evaluations", "hard_threshold_evaluations", "soft_threshold_evaluations", "max_conservation_residual", "max_node_conservation_residual"]}
        stats.update(nodes=0, leaves=0, max_depth=0, internal_nodes=0, stop_reasons={},
                     mean_energy=0.0, mean_balance_penalty=0.0, mean_route_entropy=0.0, mean_branch_mass_entropy=0.0)
        importances = np.zeros(self.n_features_in_)
        leaf_mass = np.zeros(self.n_training_samples_)
        minimum = float("inf")
        stack = [self.root_]
        while stack:
            node = stack.pop()
            stats["nodes"] += 1
            stats["max_depth"] = max(stats["max_depth"], node.depth)
            if node.is_leaf:
                stats["leaves"] += 1
                reason = node.stop_reason or "leaf"
                stats["stop_reasons"][reason] = stats["stop_reasons"].get(reason, 0) + 1
                leaf_mass += node.weights
                minimum = min(minimum, node.current * self.n_training_samples_)
                continue
            stats["internal_nodes"] += 1
            stats["mean_energy"] += node.energy
            stats["mean_balance_penalty"] += node.balance_penalty
            stats["mean_route_entropy"] += node.route_entropy
            stats["mean_branch_mass_entropy"] += float(self._binary_entropy(node.left_current / node.current))
            residual = abs(node.current - node.left_current - node.right_current)
            stats["max_node_conservation_residual"] = max(stats["max_node_conservation_residual"], residual)
            importances[node.feature_index] += node.current * node.gain
            stack.extend([node.right, node.left])
        for key in ["mean_energy", "mean_balance_penalty", "mean_route_entropy", "mean_branch_mass_entropy"]:
            stats[key] /= max(stats["internal_nodes"], 1)
        stats["threshold_evaluations"] = stats["hard_threshold_evaluations"] + stats["soft_threshold_evaluations"]
        stats["max_global_conservation_residual"] = float(np.max(np.abs(leaf_mass - self.root_.weights)))
        stats["leaf_total_current_error"] = abs(float(leaf_mass.sum()) - self.root_.current)
        stats["min_leaf_equivalent_samples"] = float(minimum)
        stats["energy_balance_redundant"] = bool(self._branch_conductances_[0] == self._branch_conductances_[1])
        self.feature_importances_ = importances / importances.sum() if importances.sum() > 0 else importances
        self.fit_stats_ = stats

    def audit(self):
        self._check_fitted()
        self._refresh_audit_stats()
        out = deepcopy(self.fit_stats_)
        out["feature_conductance_history_length"] = len(self.feature_conductance_history_)
        out["training_stop_reasons"] = deepcopy(self.training_stop_reasons_)
        return out

    def get_feature_conductance(self):
        """Mean final conductance of CURRENT surviving internal nodes."""
        self._check_fitted()
        nodes = self._internal_nodes_bottom_up(self.root_)
        if not nodes:
            return np.ones(self.n_features_in_)
        return np.mean([node.feature_conductances for node in nodes], axis=0)


class ASCCClassifier(ClassifierMixin, ASCCDecisionTree):
    """Scikit-learn compatible classification ASCC-DT-G estimator."""

    def __init__(
        self, candidate_k=16,
        max_depth=5,
        min_samples_split=4,
        min_samples_leaf=2,
        min_node_current=1e-06,
        min_child_current=1e-05,
        min_gain=1e-10,
        beta=5.0,
        energy_weight=0.0,
        balance_weight=0.01,
        complexity_weight=0.001,
        feature_cost_weight=0.0,
        feature_costs=None,
        conductance_lr=0.1,
        conductance_l1=0.01,
        conductance_min=1e-06,
        conductance_max=1000000.0,
        branch_conductance=1.0,
        max_thresholds=64,
        standardize=True,
        criterion=None,
        epsilon=1e-12,
        weight_cutoff=1e-15,
        random_state=0,
    ):
        super().__init__(
            task='classification',
            candidate_k=candidate_k,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            min_node_current=min_node_current,
            min_child_current=min_child_current,
            min_gain=min_gain,
            beta=beta,
            energy_weight=energy_weight,
            balance_weight=balance_weight,
            complexity_weight=complexity_weight,
            feature_cost_weight=feature_cost_weight,
            feature_costs=feature_costs,
            conductance_lr=conductance_lr,
            conductance_l1=conductance_l1,
            conductance_min=conductance_min,
            conductance_max=conductance_max,
            branch_conductance=branch_conductance,
            max_thresholds=max_thresholds,
            standardize=standardize,
            criterion=criterion,
            epsilon=epsilon,
            weight_cutoff=weight_cutoff,
            random_state=random_state,
        )


class ASCCRegressor(RegressorMixin, ASCCDecisionTree):
    """Scikit-learn compatible regression ASCC-DT-G estimator."""

    def __init__(
        self, candidate_k=16,
        max_depth=5,
        min_samples_split=4,
        min_samples_leaf=2,
        min_node_current=1e-06,
        min_child_current=1e-05,
        min_gain=1e-10,
        beta=5.0,
        energy_weight=0.0,
        balance_weight=0.01,
        complexity_weight=0.001,
        feature_cost_weight=0.0,
        feature_costs=None,
        conductance_lr=0.1,
        conductance_l1=0.01,
        conductance_min=1e-06,
        conductance_max=1000000.0,
        branch_conductance=1.0,
        max_thresholds=64,
        standardize=True,
        criterion=None,
        epsilon=1e-12,
        weight_cutoff=1e-15,
        random_state=0,
    ):
        super().__init__(
            task='regression',
            candidate_k=candidate_k,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            min_node_current=min_node_current,
            min_child_current=min_child_current,
            min_gain=min_gain,
            beta=beta,
            energy_weight=energy_weight,
            balance_weight=balance_weight,
            complexity_weight=complexity_weight,
            feature_cost_weight=feature_cost_weight,
            feature_costs=feature_costs,
            conductance_lr=conductance_lr,
            conductance_l1=conductance_l1,
            conductance_min=conductance_min,
            conductance_max=conductance_max,
            branch_conductance=branch_conductance,
            max_thresholds=max_thresholds,
            standardize=standardize,
            criterion=criterion,
            epsilon=epsilon,
            weight_cutoff=weight_cutoff,
            random_state=random_state,
        )
