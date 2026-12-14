import tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from ahdt import AdaptiveDiscretizer,AHDT
from exact_ahdt_preprocess import ExactAdaptiveDiscretizer


class ExactDiscretizerChecks(unittest.TestCase):
    def test_native_equivalence_bins_centroids_tree_and_probabilities(self):
        rng=np.random.default_rng(20261128)
        X=np.column_stack([np.ones(29),rng.normal(size=(29,5)),rng.integers(5,size=(29,4))])
        y=np.arange(29)%3;T=rng.normal(size=(13,10))
        native=AdaptiveDiscretizer(k_max=5);Z=native.fit_transform(X)
        fast=ExactAdaptiveDiscretizer(k_max=5);Q=fast.fit_transform(X)
        np.testing.assert_array_equal(Z,Q)
        for a,b in zip(native.centers_,fast.centers_):np.testing.assert_array_equal(a,b)
        a=AHDT(max_depth=3,min_samples_split=5).fit(X,y,(native,Z))
        b=AHDT(max_depth=3,min_samples_split=5).fit(X,y,(fast,Q))
        self.assertEqual(a.structure(),b.structure());np.testing.assert_array_equal(a.predict_proba(T),b.predict_proba(T))

    def test_checkpoint_resume_and_wrong_input_rejection(self):
        X=np.random.default_rng(321).normal(size=(19,7))
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'state.npz'
            a=ExactAdaptiveDiscretizer(k_max=4,checkpoint_path=path,checkpoint_every=3)
            expected=a.fit_transform(X)
            b=ExactAdaptiveDiscretizer(k_max=4,checkpoint_path=path,checkpoint_every=3)
            np.testing.assert_array_equal(b.fit_transform(X),expected);self.assertEqual(b.resumed_columns_,7)
            with self.assertRaisesRegex(ValueError,'does not match'):
                ExactAdaptiveDiscretizer(k_max=4,checkpoint_path=path).fit_transform(X+.1)

    def test_unsupported_kernel_uses_original_reference(self):
        X=np.array([[0.,0.],[.1,1.],[.9,2.],[1.,3.]])
        with patch('exact_ahdt_preprocess.kernel_module',return_value=None):
            model=ExactAdaptiveDiscretizer(k_max=2);actual=model.fit_transform(X)
        target=AdaptiveDiscretizer(k_max=2).fit_transform(X)
        self.assertEqual(model.actual_backend_,'sklearn_reference')
        np.testing.assert_array_equal(actual,target)


if __name__=='__main__':unittest.main()
