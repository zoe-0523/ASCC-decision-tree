import unittest
import numpy as np
from nominal_id3 import CategoricalID3,discretize

class NominalID3Checks(unittest.TestCase):
    def test_three_branches_not_cart_binary(self):
        X=np.array([[0],[0],[1],[1],[2],[2]]);y=np.array([0,0,1,1,2,2])
        m=CategoricalID3().fit(X,y)
        self.assertEqual(set(m.root_['children']),{0,1,2})
        np.testing.assert_array_equal(m.predict_proba(X).argmax(1),y)
        self.assertEqual(m.structure()['leaves'],3)

    def test_xor_zero_gain_can_continue(self):
        X=np.array([[0,0],[0,1],[1,0],[1,1]]);y=np.array([0,1,1,0])
        m=CategoricalID3().fit(X,y)
        np.testing.assert_array_equal(m.predict_proba(X).argmax(1),y)
        self.assertEqual(m.root_['feature'],0)
        for child in m.root_['children'].values():self.assertEqual(child['feature'],1)

    def test_matches_independent_scalar_information_gain(self):
        rng=np.random.default_rng(127)
        for _ in range(20):
            X=rng.integers(0,3,(33,8));y=rng.integers(0,3,33)
            def entropy(y):
                c=np.bincount(y,minlength=3);p=c[c>0]/len(y);return -sum(float(v)*np.log2(v) for v in p)
            gains=[]
            for j in range(8):gains.append(entropy(y)-sum(np.mean(X[:,j]==v)*entropy(y[X[:,j]==v]) for v in np.unique(X[:,j])))
            m=CategoricalID3(max_depth=1).fit(X,y)
            self.assertEqual(m.root_['feature'],int(np.argmax(gains)))
            self.assertAlmostEqual(m.root_['gain'],max(gains),places=12)

    def test_unseen_category_fallback(self):
        m=CategoricalID3().fit(np.array([[0],[0],[1]]),np.array([0,0,1]))
        np.testing.assert_allclose(m.predict_proba([[2]])[0],[2/3,1/3])

    def test_constant_columns_and_minimum_child(self):
        X=np.array([[0,0],[0,0],[0,1]]);y=np.array([0,0,1])
        m=CategoricalID3(min_samples_leaf=2).fit(X,y)
        self.assertIsNone(m.root_['feature'])

    def test_discretizer_uses_given_training_edges(self):
        edge=np.array([[1.],[2.]])
        np.testing.assert_array_equal(discretize(np.array([[-100.],[1.5],[100.]]),edge).ravel(),[0,1,2])
