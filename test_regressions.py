"""Behavioral contracts of the ASCC decision tree."""
import pickle
import unittest
import numpy as np
from sklearn.base import clone, is_classifier, is_regressor
from sklearn.datasets import make_classification, make_regression
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from ascc_dt import ASCCClassifier, ASCCRegressor, ASCCDecisionTree


def leaves(node):
    return [node] if node.is_leaf else leaves(node.left) + leaves(node.right)


def scalar_prediction(model, row, node=None, path=1.0):
    node = model.root_ if node is None else node
    if node.is_leaf:
        return path * (node.leaf_probability if model.task == 'classification' else node.leaf_prediction)
    z = np.clip(model.beta * (node.threshold - row[node.feature_index]) + np.log(node.branch_conductance_left) - np.log(node.branch_conductance_right), -60, 60)
    q = 1 / (1 + np.exp(-z))
    return scalar_prediction(model, row, node.left, path*q) + scalar_prediction(model, row, node.right, path*(1-q))


class RegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X, cls.y = make_classification(n_samples=90, n_features=7, n_informative=4, n_redundant=1, n_classes=3, random_state=41)
        cls.Xr, cls.yr = make_regression(n_samples=100, n_features=6, n_informative=4, random_state=42)

    def clf(self, **params):
        return ASCCClassifier(**dict(dict(max_depth=3, candidate_k=4, max_thresholds=16), **params))

    def reg(self, **params):
        return ASCCRegressor(**dict(dict(max_depth=3, candidate_k=4, max_thresholds=16), **params))

    def test_text_labels_and_single_class(self):
        labels = np.array(['类别_' + str(v) for v in self.y])
        m = self.clf().fit(self.X, labels)
        self.assertEqual(m.predict(self.X).dtype.kind, 'U')
        self.assertTrue(set(m.predict(self.X)) <= set(labels))
        m.fit(self.X, np.full(len(labels), '唯一类别'))
        np.testing.assert_array_equal(m.predict(self.X), np.full(len(labels), '唯一类别'))
        np.testing.assert_allclose(m.predict_proba(self.X), 1)
        self.assertEqual(m.prune_with_validation(self.X, np.full(len(labels), '唯一类别'))['final_loss'], 0)

    def test_classification_rejects_invalid_targets(self):
        for y in [np.full(len(self.y), np.nan), np.linspace(0, 1, len(self.y))]:
            with self.subTest(y=y[:2]):
                with self.assertRaises(ValueError): self.clf().fit(self.X, y)

    def test_min_leaf_can_prevent_all_splits(self):
        m = self.clf(min_samples_leaf=91).fit(self.X, self.y)
        self.assertEqual(m.audit()['nodes'], 1)

    def test_every_child_meets_root_equivalent_sample_mass(self):
        m = self.clf(max_depth=6, min_samples_leaf=8).fit(self.X, self.y)
        self.assertGreater(m.audit()['nodes'], 1)
        for n in leaves(m.root_): self.assertGreaterEqual(n.current*len(self.y), 8-1e-10)

    def test_min_split_mass_and_post_set_params_validation(self):
        m = self.clf(min_samples_split=91).fit(self.X, self.y)
        self.assertEqual(m.audit()['nodes'], 1)
        m.set_params(max_depth=1.5)
        with self.assertRaises(ValueError): m.fit(self.X, self.y)
        with self.assertRaises(NotFittedError): m.predict(self.X)

    def test_bounded_mean_one_conductances(self):
        m = self.clf(conductance_min=.8, conductance_max=1.2, conductance_lr=5).fit(self.X, self.y)
        for g in m.feature_conductance_history_:
            self.assertGreaterEqual(g.min(), .8)
            self.assertLessEqual(g.max(), 1.2)
            self.assertAlmostEqual(g.mean(), 1, places=11)
        for bounds in [(2, 3), (.1, .9), (0, 2)]:
            with self.subTest(bounds=bounds):
                with self.assertRaises(ValueError): self.clf(conductance_min=bounds[0], conductance_max=bounds[1]).fit(self.X, self.y)

    def test_extreme_conductance_bounds_remain_feasible(self):
        m=self.clf(conductance_min=1e-300,conductance_max=1e300).fit(self.X,self.y)
        for g in m.feature_conductance_history_:
            self.assertTrue(np.all(np.isfinite(g)))
            self.assertAlmostEqual(g.mean(),1,places=11)

    def test_large_finite_features_and_targets_do_not_overflow(self):
        X=np.array([[-1e308],[-5e307],[5e307],[1e308]])
        m=ASCCClassifier(max_depth=1,min_samples_split=2,min_samples_leaf=1).fit(X,np.array([0,0,1,1]))
        self.assertTrue(np.all(np.isfinite(m.predict_proba(X))))
        r=ASCCRegressor(max_depth=1,min_samples_split=2,min_samples_leaf=1).fit(X,X[:,0])
        self.assertTrue(np.all(np.isfinite(r.predict(X))))

    def test_no_feature_cost_parameter_mutation_and_clone(self):
        costs = np.arange(self.X.shape[1], dtype=float)
        m = self.clf(feature_costs=costs)
        c = clone(m)
        self.assertIs(m.feature_costs, costs)
        np.testing.assert_array_equal(c.feature_costs, costs)
        self.assertTrue(is_classifier(m)); self.assertTrue(is_regressor(self.reg()))
        m.set_params(feature_cost_weight=.2).fit(self.X, self.y)
        np.testing.assert_array_equal(costs, np.arange(self.X.shape[1]))

    def test_gridsearch_pipeline_and_regression_cross_validation(self):
        search = GridSearchCV(make_pipeline(StandardScaler(), self.clf(max_depth=2)), {'asccclassifier__candidate_k':[2,4]}, cv=2, error_score='raise')
        search.fit(self.X, self.y)
        self.assertTrue(np.isfinite(search.best_score_))
        scores = cross_val_score(self.reg(max_depth=2), self.Xr, self.yr, cv=2, error_score='raise')
        self.assertTrue(np.all(np.isfinite(scores)))

    def test_zero_weight_rows_do_not_affect_preprocessing_or_fit(self):
        X = np.vstack([self.X, np.full((1, self.X.shape[1]), 1e50)])
        y = np.r_[self.y, 999]
        a = self.clf().fit(X, y, np.r_[np.ones(len(self.y)), 0])
        b = self.clf().fit(self.X, self.y)
        np.testing.assert_array_equal(a.classes_, b.classes_)
        np.testing.assert_allclose(a.predict_proba(self.X), b.predict_proba(self.X), atol=1e-13, rtol=0)

    def test_weight_scaling_tiny_and_huge_is_finite_and_invariant(self):
        w = np.linspace(.1, 1, len(self.y))
        p = self.clf().fit(self.X, self.y, w).predict_proba(self.X)
        for multiplier in [1e-300, 1e308]:
            q = self.clf().fit(self.X, self.y, w*multiplier).predict_proba(self.X)
            np.testing.assert_allclose(p, q, atol=2e-12, rtol=0)

    def test_global_conservation_and_probability_normalization(self):
        m = self.clf(max_depth=5).fit(self.X, self.y, np.linspace(0, 3, len(self.y)))
        a = m.audit()
        for k in ['max_conservation_residual','max_node_conservation_residual','max_global_conservation_residual','leaf_total_current_error']:
            self.assertLess(a[k], 1e-12)
        np.testing.assert_allclose(m.predict_proba(self.X).sum(1), 1, atol=1e-13, rtol=0)

    def test_batch_prediction_matches_independent_scalar_paths(self):
        for model, X, y in [(self.clf(branch_conductance=(2.,1.)),self.X,self.y),(self.reg(),self.Xr,self.yr)]:
            model.fit(X,y)
            many = np.tile(X[:11], (390,1))  # Cross the 2048-row batch boundary.
            prepared = model._prepare_predict_X(many)
            ref = np.array([scalar_prediction(model,row) for row in prepared])
            if model.task=='classification':
                ref /= ref.sum(1,keepdims=True)
                np.testing.assert_allclose(model.predict_proba(many),ref,atol=1e-13,rtol=0)
            else:
                ref = ref*model._target_scale_ + model._target_offset_
                np.testing.assert_allclose(model.predict(many),ref,atol=1e-10,rtol=1e-12)

    def test_regression_target_scale_and_offset_equivariance(self):
        a = self.reg().fit(self.Xr,self.yr)
        b = self.reg().fit(self.Xr,self.yr*1e-6+7)
        np.testing.assert_allclose(b.predict(self.Xr), a.predict(self.Xr)*1e-6+7, atol=1e-10, rtol=0)
        self.assertEqual(a.audit()['nodes'],b.audit()['nodes'])

    def test_entropy_measures_have_distinct_meanings(self):
        m = self.clf().fit(self.X,self.y)
        self.assertLessEqual(m.audit()['mean_route_entropy'], m.audit()['mean_branch_mass_entropy']+1e-12)
        xp=m._prepare_predict_X(self.X);n=m.root_
        q=m._route_probability(xp[:,n.feature_index],n.threshold,n.branch_conductance_left,n.branch_conductance_right)
        q=np.clip(q,1e-15,1-1e-15)
        entropy=np.sum(n.weights*(-q*np.log(q)-(1-q)*np.log(1-q)))/n.current
        self.assertAlmostEqual(n.route_entropy,entropy,places=12)

    def test_energy_redundancy_is_exposed_and_default_penalty_is_off(self):
        m=self.clf().fit(self.X,self.y)
        self.assertEqual(m.energy_weight,0)
        self.assertTrue(m.audit()['energy_balance_redundant'])
        for n in m._internal_nodes_bottom_up(m.root_): self.assertAlmostEqual(n.energy,(1+n.balance_penalty)/2,places=12)
        n=self.clf(branch_conductance=(2.,1.)).fit(self.X,self.y)
        self.assertFalse(n.audit()['energy_balance_redundant'])
        self.assertAlmostEqual(float(n._route_probability(np.array([0.]),0.,2.,1.)[0]),2/3,places=14)

    def test_hard_and_soft_threshold_counters_are_separate(self):
        m=self.clf(max_depth=1).fit(self.X,self.y);a=m.audit()
        self.assertEqual(a['candidate_evaluations'],self.X.shape[1])
        self.assertEqual(a['soft_feature_evaluations'],4)
        self.assertEqual(a['threshold_evaluations'],a['hard_threshold_evaluations']+a['soft_threshold_evaluations'])

    def test_pruning_nonincrease_and_total_tolerance_budget(self):
        for m,X,y in [(self.clf(max_depth=4),self.X,self.y),(self.reg(max_depth=4),self.Xr,self.yr)]:
            xt,xv,yt,yv=train_test_split(X,y,test_size=.3,random_state=6)
            m.fit(xt,yt);before=m.audit()['nodes'];r=m.prune_with_validation(xv,yv,tolerance=.01)
            self.assertLessEqual(r['final_loss'],r['before_loss']+.01+1e-12)
            self.assertLessEqual(m.audit()['nodes'],before)
            self.assertEqual(sum(m.audit()['stop_reasons'].values()),m.audit()['leaves'])
            self.assertLess(m.audit()['max_global_conservation_residual'],1e-12)

    def test_invalid_pruning_inputs_do_not_mutate_model(self):
        m=self.clf().fit(self.X,self.y);before=m.predict_proba(self.X)
        for x,y,tol in [(self.X,self.y[:-1],0),(self.X,np.full(len(self.y),999),0),(self.X,self.y,-1)]:
            with self.assertRaises(ValueError): m.prune_with_validation(x,y,tolerance=tol)
            np.testing.assert_array_equal(m.predict_proba(self.X),before)
        r=self.reg().fit(self.Xr,self.yr);before=r.predict(self.Xr)
        with self.assertRaises(ValueError):r.prune_with_validation(self.Xr,np.full(len(self.yr),np.nan))
        np.testing.assert_array_equal(r.predict(self.Xr),before)

    def test_audit_returns_independent_nested_data(self):
        m=self.clf().fit(self.X,self.y);a=m.audit();a['stop_reasons']['changed']=999
        self.assertNotIn('changed',m.audit()['stop_reasons'])

    def test_pickle_roundtrip(self):
        for m,X,y in [(self.clf(),self.X,self.y),(self.reg(),self.Xr,self.yr)]:
            m.fit(X,y);loaded=pickle.loads(pickle.dumps(m))
            np.testing.assert_array_equal(m.predict(X),loaded.predict(X))

    def test_missing_constant_and_infinite_features(self):
        for X in [np.ones_like(self.X),np.full_like(self.X,np.nan),np.where(np.arange(self.X.size).reshape(self.X.shape)%13==0,np.inf,self.X)]:
            m=self.clf().fit(X,self.y)
            self.assertTrue(np.all(np.isfinite(m.predict_proba(X))))

    def test_invalid_hyperparameters_and_inputs(self):
        invalid=[{'beta':float('nan')},{'energy_weight':-1},{'candidate_k':1.5},{'max_thresholds':True},{'branch_conductance':(1,0)},{'epsilon':0},{'feature_costs':[1,2]}]
        for params in invalid:
            with self.subTest(params=params):
                with self.assertRaises(ValueError):self.clf(**params).fit(self.X,self.y)
        m=self.clf()
        with self.assertRaises(NotFittedError):m.predict(self.X)
        with self.assertRaises(ValueError):m.fit(self.X.astype(complex),self.y)
        m.fit(self.X,self.y)
        with self.assertRaises(ValueError):m.predict(self.X[:,:-1])

    def test_vectorized_splits_match_scalar_candidate_search(self):
        # A separate scalar objective catches cumulative/batched search errors.
        for model,X,y in [(self.clf(max_depth=0),self.X,self.y),(self.reg(max_depth=0),self.Xr,self.yr)]:
            model.fit(X,y);xp=model._prepare_predict_X(X);w=model.root_.weights
            if model.task=='classification': work=np.searchsorted(model.classes_,y)
            else: work=(y-model._target_offset_)/model._target_scale_
            values=xp[:,2];parent=model._impurity(work,w);thresholds=model._thresholds(values)
            hard=[];soft=[]
            for t in thresholds:
                q=(values<t).astype(float);left=w*q;right=w*(1-q)
                if min(left.sum(),right.sum())+1e-14>=model._leaf_current_min_:
                    hard.append((t,(parent-(left.sum()*model._impurity(work,left)+right.sum()*model._impurity(work,right))/w.sum())/parent))
                q=1/(1+np.exp(np.clip(model.beta*(values-t),-60,60)));left=w*q;right=w*(1-q)
                if min(left.sum(),right.sum())+1e-14>=model._leaf_current_min_:
                    gain=(parent-(left.sum()*model._impurity(work,left)+right.sum()*model._impurity(work,right))/w.sum())/parent
                    b=((left.sum()-right.sum())/w.sum())**2
                    score=gain-model.balance_weight*b-model.complexity_weight
                    soft.append((t,score))
            ht,hg=model._best_hard_split(values,work,w);st,si=model._best_soft_split(values,work,w,1,1,0)
            bh=max(hard,key=lambda z:z[1]);bs=max(soft,key=lambda z:z[1])
            self.assertAlmostEqual(ht,bh[0],places=12);self.assertAlmostEqual(hg,bh[1],places=11)
            self.assertAlmostEqual(st,bs[0],places=12);self.assertAlmostEqual(si['score'],bs[1],places=11)


if __name__=='__main__':unittest.main()
