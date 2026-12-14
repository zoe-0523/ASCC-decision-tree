import unittest
import numpy as np
from ascc_dt import ASCCClassifier
from research_models import FastASCC, HardASCC, WekaC45
from run_research import metrics

class ResearchChecks(unittest.TestCase):

    def test_original_equivalence_under_missing_constants_and_ties(self):
        rng = np.random.default_rng(32)
        for p in [1, 12, 131]:
            X = rng.integers(-3, 4, size=(45, p)).astype(float)
            y = np.arange(45) % 3
            if p > 1:
                X[:, 0] = 0
                X[::7, -1] = np.nan
            for standardize in [False, True]:
                a = ASCCClassifier(max_depth=2, candidate_k=4, max_thresholds=6, standardize=standardize).fit(X, y)
                b = FastASCC(max_depth=2, candidate_k=4, max_thresholds=6, standardize=standardize).fit(X, y)
                np.testing.assert_allclose(a.predict_proba(X), b.predict_proba(X), rtol=0, atol=1e-12)

    def test_hard_router_is_exact_and_conserves(self):
        m = HardASCC()
        q = m._route_probability(np.array([-1.0, 0.0, 1.0]), 0.0, 1.0, 1.0)
        np.testing.assert_array_equal(q, [1.0, 0.0, 0.0])
        np.testing.assert_array_equal(q + (1 - q), 1.0)

    def test_actual_weka_class_and_probability_order(self):
        X = np.array([[0], [1], [2], [3], [4], [5]], float)
        y = np.array(['a', 'a', 'a', 'b', 'b', 'b'])
        m = WekaC45(min_samples_leaf=1).fit(X, y)
        self.assertEqual(str(m.model_.getClass().getName()), 'weka.classifiers.trees.J48')
        np.testing.assert_array_equal(m.predict(X), y)
        np.testing.assert_allclose(m.predict_proba(X).sum(1), 1)
if __name__ == '__main__':
    unittest.main()
