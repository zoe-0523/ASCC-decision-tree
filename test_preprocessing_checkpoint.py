import tempfile,unittest
from pathlib import Path
import numpy as np
from ahdt import AdaptiveDiscretizer


class PreprocessingRecoveryTests(unittest.TestCase):
    def test_interrupted_fit_resumes_with_identical_bins_and_centers(self):
        X=np.random.default_rng(73).normal(size=(24,7));X[:,0]=4.
        reference=AdaptiveDiscretizer();expected=reference.fit_transform(X)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint=Path(directory)/'inner0.npz'
            def interrupt(done,total):
                if done==2:raise InterruptedError('Simulated process interruption after a committed feature block')
            with self.assertRaises(InterruptedError):
                AdaptiveDiscretizer(checkpoint_path=checkpoint,checkpoint_every=2,on_checkpoint=interrupt).fit_transform(X)
            restored=AdaptiveDiscretizer(checkpoint_path=checkpoint,checkpoint_every=2)
            np.testing.assert_array_equal(restored.fit_transform(X),expected)
            for a,b in zip(restored.centers_,reference.centers_):np.testing.assert_array_equal(a,b)
            np.testing.assert_array_equal(restored.transform(X),expected)
            finished=AdaptiveDiscretizer(checkpoint_path=checkpoint)
            np.testing.assert_array_equal(finished.fit_transform(X),expected)

    def test_different_training_data_or_configuration_is_rejected(self):
        X=np.random.default_rng(43).normal(size=(15,3))
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'subset.npz'
            AdaptiveDiscretizer(checkpoint_path=path).fit_transform(X)
            changed=X.copy();changed[0,0]+=.01
            with self.assertRaises(ValueError):AdaptiveDiscretizer(checkpoint_path=path).fit_transform(changed)
            with self.assertRaises(ValueError):AdaptiveDiscretizer(seed=1,checkpoint_path=path).fit_transform(X)


if __name__=='__main__':unittest.main(verbosity=2)
