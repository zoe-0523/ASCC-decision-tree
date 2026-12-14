"""Six requested columns, using one-vs-rest class rates and macro averaging.

Sensitivity is deliberately identical to recall_macro. Accuracy is overall
multiclass accuracy; F1 is the mean of class F1 values, not the harmonic
mean of macro precision and macro recall. Zero denominators yield zero.
"""
from __future__ import annotations

import numpy as np

METRICS = ("accuracy", "precision_macro", "recall_macro", "f1_macro",
           "specificity_macro", "sensitivity_macro")


def confusion_counts(y_true, y_pred, n_classes):
    if not isinstance(n_classes, (int, np.integer)) or n_classes < 2:
        raise ValueError("n_classes must include at least two classes")
    y = np.asarray(y_true)
    p = np.asarray(y_pred)
    if y.ndim != 1 or p.ndim != 1 or len(y) != len(p) or not len(y):
        raise ValueError("Nonempty one-dimensional labels of equal length required")
    if y.dtype.kind not in "iu" or p.dtype.kind not in "iu":
        raise ValueError("Labels must be encoded as integer class indices")
    if np.any(y < 0) or np.any(y >= n_classes) or np.any(p < 0) or np.any(p >= n_classes):
        raise ValueError("Class index out of range")
    cm = np.bincount(n_classes * y + p, minlength=n_classes*n_classes).reshape(n_classes,n_classes)
    tp = np.diag(cm).copy()
    fn = cm.sum(axis=1) - tp
    fp = cm.sum(axis=0) - tp
    tn = len(y) - tp - fn - fp
    assert np.all(tn >= 0)
    assert np.all(tp + tn + fp + fn == len(y))
    return cm, tp, tn, fp, fn


def _ratio(numerator, denominator):
    return np.divide(numerator, denominator, out=np.zeros_like(numerator,dtype=float), where=denominator!=0)


def classification_metrics(y_true, y_pred, n_classes):
    cm, tp, tn, fp, fn = confusion_counts(y_true, y_pred, n_classes)
    recall = float(_ratio(tp, tp+fn).mean())
    result = {
        "accuracy": float(tp.sum()/cm.sum()),
        "precision_macro": float(_ratio(tp, tp+fp).mean()),
        "recall_macro": recall,
        "f1_macro": float(_ratio(2*tp, 2*tp+fp+fn).mean()),
        "specificity_macro": float(_ratio(tn, tn+fp).mean()),
        "sensitivity_macro": recall,
    }
    assert tuple(result) == METRICS
    assert all(np.isfinite(v) and 0 <= v <= 1 for v in result.values())
    return result


def probability_metrics(y_true, probabilities):
    prob = np.asarray(probabilities, dtype=float)
    if prob.ndim != 2 or prob.shape[1] < 2 or len(prob) != len(y_true):
        raise ValueError("Probability matrix shape does not match labels")
    if not np.isfinite(prob).all() or np.any(prob < 0) or np.any(prob > 1):
        raise ValueError("Probabilities must be finite and between zero and one")
    if not np.allclose(prob.sum(axis=1), 1, rtol=0, atol=1e-10):
        raise ValueError("Each probability row must sum to one")
    return classification_metrics(y_true, prob.argmax(axis=1), prob.shape[1])
