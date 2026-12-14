import unittest
import numpy as np
from ccfdt import CCFDT,conflict,best_split,slow_split_scores


class CCFDTChecks(unittest.TestCase):
    def test_paper_toy_example(self):
        X=np.array([[.10,.18],[.16,.24],[.22,.16],[.30,.30],[.42,.52],[.48,.48],[.56,.56],[.62,.44],[.74,.70],[.82,.76],[.88,.86],[.68,.62]])
        y=np.array([0,0,0,1,0,1,0,1,1,1,1,0])
        model=CCFDT(n_neighbors=3,gamma=.1342,tau=.5).fit(X,y)
        G=model.root_graph_;all_indices=np.arange(12)
        left=np.flatnonzero(X[:,1]<=.5);right=np.flatnonzero(X[:,1]>.5)
        parent=conflict(G,y,all_indices)
        l=conflict(G,y,left);r=conflict(G,y,right)
        self.assertAlmostEqual(parent,.4787,delta=.0002)
        self.assertAlmostEqual(l,.3077,delta=.0002)
        self.assertAlmostEqual(r,.2646,delta=.0002)
        self.assertAlmostEqual(parent-(l+r)/2,.1926,delta=.0002)

    def test_all_thresholds_match_literal_oracle(self):
        rng=np.random.default_rng(20261126)
        for n,p in [(5,3),(12,7),(20,40)]:
            X=np.round(rng.normal(size=(n,p)),1);y=rng.integers(3,size=n)
            model=CCFDT(n_neighbors=3,max_depth=0).fit(X,y)
            for leaf in [1,2]:
                for chunk in [1,5,32]:
                    with self.subTest(n=n,p=p,leaf=leaf,chunk=chunk):
                        values=slow_split_scores(X,y,model.root_graph_,leaf,.5)
                        actual=[]
                        found=best_split(X,y,model.root_graph_,np.arange(n),leaf,.5,chunk,actual)
                        self.assertEqual(len(actual),len(values))
                        for observed,expected in zip(actual,values):
                            self.assertEqual(observed[:2],expected[:2])
                            self.assertAlmostEqual(observed[2],expected[2],places=12)
                        if not values:self.assertIsNone(found);continue
                        best=max(v[2] for v in values)
                        first=next(v for v in values if v[2]>=best-1e-12)
                        self.assertEqual(found[0],first[0]);self.assertAlmostEqual(found[1],first[1])
                        self.assertAlmostEqual(found[2],first[2],places=12)

    def test_zero_evidence_and_constant_features(self):
        G=np.zeros((3,3));y=np.array([0,1,1])
        self.assertEqual(conflict(G,y,np.arange(3)),.5)
        model=CCFDT().fit(np.ones((3,4)),y)
        self.assertEqual(model.structure()['nodes'],1)
        np.testing.assert_allclose(model.predict_proba(np.ones((2,4))),[[1/3,2/3]]*2)

    def test_determinism_and_tree_probabilities(self):
        rng=np.random.default_rng(24);X=rng.normal(size=(40,8));y=(X[:,0]>.2).astype(int)
        a=CCFDT(n_neighbors=5).fit(X,y);b=CCFDT(n_neighbors=5).fit(X,y)
        np.testing.assert_array_equal(a.predict_proba(X),b.predict_proba(X))
        np.testing.assert_allclose(a.predict_proba(X).sum(1),1.)
        self.assertLessEqual(a.structure()['max_depth'],3)
        self.assertEqual(np.diag(a.root_graph_).sum(),0.)

    def test_training_cache_preserves_all_four_configurations(self):
        rng=np.random.default_rng(19);X=rng.normal(size=(35,9));y=rng.integers(3,size=35)
        cache={}
        for depth in [3,5]:
            for leaf in [1,2]:
                ordinary=CCFDT(max_depth=depth,min_samples_leaf=leaf,n_neighbors=5).fit(X,y)
                cached=CCFDT(max_depth=depth,min_samples_leaf=leaf,n_neighbors=5).fit(X,y,cache=cache)
                np.testing.assert_array_equal(ordinary.predict_proba(X),cached.predict_proba(X))
                self.assertEqual(ordinary.structure(),cached.structure())
        original=cache['fingerprint']
        changed=X.copy();changed[0,0]+=1
        CCFDT(n_neighbors=5).fit(changed,y,cache=cache)
        self.assertNotEqual(original,cache['fingerprint'])


if __name__=='__main__':unittest.main(verbosity=2)
