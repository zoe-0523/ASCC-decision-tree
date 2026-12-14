from pathlib import Path
import importlib.util,unittest
import numpy as np
from ahdt import AHDT,AdaptiveDiscretizer,dispersion_ratios,relief_weights,adaptive_alpha,repair_singletons


class AHDTChecks(unittest.TestCase):
    def test_merged_cluster_is_not_merged_again_as_a_singleton(self):
        for backend in ['sklearn','compiled']:
            labels,centers=repair_singletons(np.array([0.,1.,10.,11.]),np.arange(4),42,backend)
            self.assertEqual(len(centers),2)
            self.assertEqual(labels[0],labels[1]);self.assertEqual(labels[2],labels[3])
            self.assertNotEqual(labels[0],labels[2])

    def test_dispersion_ratio_hand_example(self):
        X=np.array([[0,5],[0,5],[0,5],[0,5],[1,5],[2,5]])
        y=np.array([0,0,0,1,1,1])
        np.testing.assert_allclose(dispersion_ratios(X,y),[np.sqrt(.5),0.],atol=1e-14)
        self.assertEqual(float(dispersion_ratios(y[:,None],y)[0]),0.)

    def test_relief_and_alpha_hand_examples(self):
        X=np.array([[0],[0],[1],[1]]);y=np.array([0,0,1,1])
        self.assertEqual(float(relief_weights(X,y)[0]),1.)
        self.assertAlmostEqual(adaptive_alpha(y,1),.432)
        self.assertAlmostEqual(adaptive_alpha(np.array([0]*9+[1]),100),.56)

    def test_scoring_equations_match_paper_linked_source(self):
        path=Path(__file__).resolve().parents[1]/'reference_source/AHDT/model.py'
        spec=importlib.util.spec_from_file_location('paper_linked_ahdt_scoring',path)
        author=importlib.util.module_from_spec(spec);spec.loader.exec_module(author)
        rng=np.random.default_rng(26)
        for n in [35,115]:
            X=rng.normal(size=(n,6));X[:,5]=1.;y=rng.integers(3,size=n)
            reference=author.AHDT(random_state=42)
            expected_dr=[reference._calculate_dispersion_ratio(X,y,j) for j in range(6)]
            expected_relief=[reference._calculate_feature_weight_relieff(X,y,j) for j in range(6)]
            np.testing.assert_allclose(dispersion_ratios(X,y),expected_dr,rtol=0,atol=1e-12)
            np.testing.assert_allclose(relief_weights(X,y),expected_relief,rtol=0,atol=1e-12)
            self.assertAlmostEqual(adaptive_alpha(y,6),reference._calculate_adaptive_alpha(X,y))

    def test_discretization_fit_predict_consistency(self):
        rng=np.random.default_rng(53);X=rng.normal(size=(35,3));X[:,2]=4
        a=AdaptiveDiscretizer();Z=a.fit_transform(X)
        np.testing.assert_array_equal(Z,a.transform(X))
        self.assertTrue(all(1<=k<=10 for k in a.selected_k_))
        np.testing.assert_array_equal(Z[:,2],np.zeros(35))
        first=[v.copy() for v in a.centers_];a.transform(X+100)
        for before,after in zip(first,a.centers_):np.testing.assert_array_equal(before,after)
        b=AdaptiveDiscretizer();np.testing.assert_array_equal(Z,b.fit_transform(X))

    def test_tree_is_multiway_and_removes_used_feature(self):
        X=np.repeat(np.arange(3),3)[:,None].astype(float);y=np.repeat(np.arange(3),3)
        discretizer=AdaptiveDiscretizer();discretizer.centers_=[np.array([0.,1.,2.])]
        model=AHDT(max_depth=8,min_samples_split=2).fit(X,y,discretized=(discretizer,X.astype(int)))
        self.assertEqual(len(model.root_['children']),3)
        np.testing.assert_array_equal(model.predict(X),y)
        self.assertEqual(model.structure()['nodes'],4)
        self.assertEqual(model.structure()['leaves'],3)

    def test_complete_discretization_backends_agree(self):
        rng=np.random.default_rng(753)
        for n,p in [(12,5),(50,16),(110,8)]:
            X=rng.normal(size=(n,p));X[:,0]=1.;X[:,1]=np.round(X[:,1])
            native=AdaptiveDiscretizer(backend='sklearn');fast=AdaptiveDiscretizer(backend='compiled')
            expected=native.fit_transform(X);actual=fast.fit_transform(X)
            np.testing.assert_array_equal(actual,expected)
            self.assertEqual(native.selected_k_,fast.selected_k_)
            for a,b in zip(native.centers_,fast.centers_):np.testing.assert_allclose(a,b,atol=1e-12,rtol=0)

    def test_pure_class_probabilities_and_validation(self):
        X=np.ones((5,2));y=np.array([1]*5)
        model=AHDT().fit(X,y)
        np.testing.assert_array_equal(model.predict_proba(X),np.ones((5,1)))
        with self.assertRaises(ValueError):model.predict_proba(np.full((2,2),np.nan))
        with self.assertRaises(ValueError):AHDT(min_samples_split=1).fit(X,y)


if __name__=='__main__':unittest.main(verbosity=2)
