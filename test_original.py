from __future__ import annotations

import unittest

import numpy as np
from sklearn.datasets import make_classification, make_regression
from sklearn.model_selection import train_test_split

from ascc_dt import ASCCClassifier, ASCCRegressor


class ASCCDecisionTreeTests(unittest.TestCase):
    def test_classification_shapes_missing_values_and_conservation(self):
        X, y = make_classification(
            n_samples=120, n_features=12, n_informative=4, n_redundant=2,
            n_classes=3, random_state=1,
        )
        X[::9, 2] = np.nan
        model = ASCCClassifier(candidate_k=5, max_depth=4, random_state=2)
        model.fit(X, y)
        proba = model.predict_proba(X[:17])
        self.assertEqual(proba.shape, (17, 3))
        self.assertTrue(np.all(np.isfinite(proba)))
        self.assertTrue(np.allclose(proba.sum(axis=1), 1.0, atol=1e-12))
        audit = model.audit()
        self.assertLessEqual(audit["max_conservation_residual"], 1e-12)
        self.assertLessEqual(audit["max_node_conservation_residual"], 1e-12)

    def test_regression_finite_predictions_and_pruning(self):
        X, y = make_regression(n_samples=140, n_features=10, n_informative=4, noise=2.0, random_state=3)
        X[::11, 5] = np.nan
        Xtr, Xv, ytr, yv = train_test_split(X, y, test_size=0.25, random_state=4)
        model = ASCCRegressor(candidate_k=4, max_depth=4, random_state=5)
        model.fit(Xtr, ytr)
        before = model.predict(Xv)
        result = model.prune_with_validation(Xv, yv)
        after = model.predict(Xv)
        self.assertEqual(before.shape, after.shape)
        self.assertEqual(after.shape, yv.shape)
        self.assertTrue(np.all(np.isfinite(after)))
        self.assertTrue(np.isfinite(result["before_loss"]))
        self.assertTrue(np.isfinite(result["final_loss"]))

    def test_deterministic_repeated_fit(self):
        X, y = make_classification(n_samples=100, n_features=8, n_informative=3, random_state=8)
        a = ASCCClassifier(candidate_k=4, max_depth=3, random_state=0).fit(X, y)
        b = ASCCClassifier(candidate_k=4, max_depth=3, random_state=0).fit(X, y)
        self.assertTrue(np.array_equal(a.predict(X), b.predict(X)))
        self.assertEqual(a.audit()["candidate_evaluations"], b.audit()["candidate_evaluations"])
        self.assertLessEqual(a.audit()["max_conservation_residual"], 1e-12)


if __name__ == "__main__":
    unittest.main()
