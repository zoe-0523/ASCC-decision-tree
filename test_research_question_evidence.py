"""Numerical/selection guards for descriptive RQ supplements; no training."""
import unittest
import numpy as np
from research_question_evidence import uncertain_mask,subset_scores,stability,MARGIN


class ResearchEvidenceGuards(unittest.TestCase):
    def test_uncertainty_mask_uses_only_fixed_probability_margin(self):
        self.assertEqual(MARGIN,.2)
        mask,margin=uncertain_mask([[.6,.4],[.9,.1],[.5,.5]])
        np.testing.assert_array_equal(mask,[True,False,True])
        np.testing.assert_allclose(margin,[.2,.8,0],rtol=0,atol=1e-15)
        mask,_=uncertain_mask([[.4,.4,.2],[.8,.1,.1]])
        np.testing.assert_array_equal(mask,[True,False])

    def test_ece_and_sum_over_classes_brier_share_exact_subset(self):
        score=subset_scores([0,1],[[.6,.4],[.9,.1]],[True,False])
        self.assertEqual(score['accuracy'],1.)
        self.assertAlmostEqual(score['ece'],.4)
        self.assertAlmostEqual(score['brier'],.32)
        self.assertEqual(score['recall_macro'],score['sensitivity_macro'])

    def test_empty_uncertainty_subset_is_not_zero_performance(self):
        score=subset_scores([0],[[.9,.1]],[False])
        self.assertTrue(all(np.isnan(value) for value in score.values()))

    def test_kuncheva_preserves_negative_chance_adjusted_values(self):
        ja,ku,reason=stability([0,1],[1,2],10)
        self.assertAlmostEqual(ja,1/3);self.assertAlmostEqual(ku,.375);self.assertEqual(reason,'')
        self.assertEqual(stability([0,1],[2,3],10)[1],-.25)

    def test_empty_unequal_and_full_feature_sets_are_explicitly_not_applicable(self):
        for a,b,p in [([],[],10),([0],[1,2],10),([0,1],[0,1],2)]:
            ja,ku,reason=stability(a,b,p)
            self.assertTrue(np.isnan(ku));self.assertTrue(reason)
        self.assertTrue(np.isnan(stability([],[],10)[0]))

    def test_invalid_probabilities_and_feature_universe_are_rejected(self):
        for probability in [[[.6,.6]],[[1.1,-.1]],[[float('nan'),1.]],[[1.]]]:
            with self.subTest(probability=probability),self.assertRaises(ValueError):uncertain_mask(probability)
        with self.assertRaises(ValueError):stability([10],[1],10)


if __name__=='__main__':unittest.main()
