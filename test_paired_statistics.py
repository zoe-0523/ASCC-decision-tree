import unittest
import numpy as np
from scipy.stats import friedmanchisquare,wilcoxon
from paired_statistics import exact_paired_wilcoxon,holm_adjust,friedman_nemenyi,best_middle_worst,tied_ranks
from comparison_tables import best_and_second


class PairedStatisticsChecks(unittest.TestCase):
    def test_exact_sign_enumeration_matches_known_cases_and_scipy(self):
        self.assertEqual(exact_paired_wilcoxon(np.zeros(15))['p_value'],1.)
        self.assertEqual(exact_paired_wilcoxon(np.ones(4))['p_value'],.125)
        self.assertEqual(exact_paired_wilcoxon([1,1,-1,-1])['p_value'],1.)
        rng=np.random.default_rng(234)
        for n in [5,9,15]:
            d=rng.normal(size=n)
            self.assertAlmostEqual(exact_paired_wilcoxon(d)['p_value'],wilcoxon(d,method='exact').pvalue)

    def test_holm_and_tie_counts(self):
        np.testing.assert_allclose(holm_adjust([.04,.001,.01]),[.04,.003,.02])
        np.testing.assert_allclose(holm_adjust([.02,.02,.01]),[.04,.04,.03])
        counts=best_middle_worst(np.array([[1.,1.,1.],[1.,.5,0.],[0.,.5,1.]]))
        np.testing.assert_array_equal(counts['best'],[2,1,2])
        np.testing.assert_array_equal(counts['worst'],[1,0,1])
        np.testing.assert_array_equal(counts['best']+counts['middle']+counts['worst'],[3,3,3])

    def test_friedman_matches_reference_with_ties(self):
        X=np.random.default_rng(944).integers(4,size=(15,8)).astype(float)
        result=friedman_nemenyi(X)
        native=friedmanchisquare(*X.T)
        self.assertAlmostEqual(result['friedman_statistic'],native.statistic,places=10)
        self.assertAlmostEqual(result['friedman_p'],native.pvalue,places=10)
        self.assertEqual(friedman_nemenyi(np.ones((15,8)))['friedman_p'],1.)
        self.assertAlmostEqual(friedman_nemenyi(np.ones((10,5)))['nemenyi_critical_difference'],1.92883,places=3)

    def test_close_ties_do_not_mark_the_same_method_as_first_and_second(self):
        values=np.array([.8,.8-.9e-12,.8-1.8e-12,.6,.5,.4])
        first,second=best_and_second(values)
        self.assertFalse(np.any(first&second))
        np.testing.assert_array_equal(first,[True,True,False,False,False,False])
        np.testing.assert_array_equal(second,[False,False,True,False,False,False])
        np.testing.assert_allclose(tied_ranks(values),[1.5,1.5,3,4,5,6])


if __name__=='__main__':unittest.main(verbosity=2)
