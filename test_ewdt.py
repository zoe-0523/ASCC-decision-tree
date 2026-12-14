import unittest
import numpy as np
from ewdt import EWDT,spectral_attribute_weights,weighted_gain_ratios


class EWDTChecks(unittest.TestCase):
    def test_spectral_weights_have_explicit_attribute_correspondence(self):
        X=np.array([[1.,0.],[-1.,0.],[0.,3.],[0.,-3.]])
        np.testing.assert_allclose(spectral_attribute_weights(X),[.25,.75],atol=1e-14)
        rng=np.random.default_rng(14);A=rng.normal(size=(9,25));A[:,7]=0.
        permutation=rng.permutation(25)
        weights=spectral_attribute_weights(A)
        self.assertAlmostEqual(weights.sum(),1.)
        self.assertEqual(weights[7],0.)
        np.testing.assert_allclose(spectral_attribute_weights(A[:,permutation]),weights[permutation],atol=1e-12)
        np.testing.assert_allclose(spectral_attribute_weights(A*7+100),weights,atol=1e-12)

    def test_weighted_entropy_gain_ratio_hand_example(self):
        Z=np.array([[0,0],[0,0],[1,0],[2,0]]);y=np.array([0,0,1,1])
        scores,support=weighted_gain_ratios(Z,y,2,np.array([.75,.25]))
        np.testing.assert_allclose(scores,[.5,0.],atol=1e-14)
        np.testing.assert_array_equal(support,[[2,1,1],[4,0,0]])

    def test_nominal_branches_and_used_attributes_removed(self):
        X=np.array([[-3.],[-2.],[2.],[3.]]);y=np.array([0,0,1,1])
        model=EWDT(max_depth=3).fit(X,y)
        self.assertEqual(len(model.root_['children']),3)
        self.assertEqual(model.structure()['nodes'],4)
        np.testing.assert_array_equal(model.predict(X),y)
        for child in model.root_['children'].values():self.assertIsNone(child['feature'])

    def test_cache_is_training_specific_and_does_not_change_results(self):
        rng=np.random.default_rng(93);X=rng.normal(size=(24,40));y=rng.integers(3,size=24);cache={}
        for d in [3,5]:
            for leaf in [1,2]:
                a=EWDT(d,leaf).fit(X,y,cache=cache);b=EWDT(d,leaf).fit(X,y)
                np.testing.assert_array_equal(a.predict_proba(X),b.predict_proba(X))
                self.assertEqual(a.structure(),b.structure())
        previous=cache['training_key'];EWDT().fit(X,1-y,cache=cache)
        self.assertNotEqual(previous,cache['training_key'])

    def test_constant_features_and_out_of_sample_processing(self):
        X=np.ones((8,3));y=np.array([0]*6+[1]*2)
        model=EWDT().fit(X,y)
        np.testing.assert_allclose(model.predict_proba(np.ones((2,3))*100),[[.75,.25],[.75,.25]])
        self.assertEqual(model.structure()['nodes'],1)
        with self.assertRaises(ValueError):model.predict_proba(np.full((1,3),np.nan))


if __name__=='__main__':unittest.main(verbosity=2)
