"""Independent hand examples and randomized confusion-matrix comparisons."""
import unittest
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, multilabel_confusion_matrix
from six_metrics import classification_metrics, probability_metrics, confusion_counts


class SixMetricsTests(unittest.TestCase):
    def test_binary_hand_counts(self):
        y=np.array([1,1,1,1,0,0,0,0,0,0]);p=np.array([1,1,1,0,1,1,0,0,0,0])
        result=classification_metrics(y,p,2)
        self.assertAlmostEqual(result['accuracy'], .7)
        self.assertAlmostEqual(result['precision_macro'], (.6+.8)/2)
        self.assertAlmostEqual(result['recall_macro'], (.75+4/6)/2)
        self.assertAlmostEqual(result['specificity_macro'], (4/6+.75)/2)
        self.assertAlmostEqual(result['f1_macro'], (6/9+8/11)/2)
        self.assertEqual(result['sensitivity_macro'],result['recall_macro'])

    def test_multiclass_hand_counts(self):
        y=np.array([0,0,0,1,1,2]);p=np.array([0,0,1,1,2,2])
        r=classification_metrics(y,p,3)
        self.assertAlmostEqual(r['accuracy'],4/6)
        self.assertAlmostEqual(r['precision_macro'],(1+.5+.5)/3)
        self.assertAlmostEqual(r['recall_macro'],(2/3+.5+1)/3)
        self.assertAlmostEqual(r['f1_macro'],(.8+.5+2/3)/3)
        self.assertAlmostEqual(r['specificity_macro'],(1+.75+.8)/3)
        self.assertNotAlmostEqual(r['specificity_macro'],r['sensitivity_macro'])

    def test_unpredicted_and_absent_class(self):
        y=np.array([0,1,1]);p=np.array([0,0,0])
        r=classification_metrics(y,p,3)
        self.assertAlmostEqual(r['precision_macro'],1/9)
        self.assertAlmostEqual(r['recall_macro'],1/3)
        self.assertAlmostEqual(r['specificity_macro'],2/3)
        self.assertEqual(r['recall_macro'],r['sensitivity_macro'])

    def test_against_independent_sklearn(self):
        rng=np.random.default_rng(20261126)
        for c in [2,3,7]:
            for n in [8,31,105]:
                for trial in range(15):
                    y=rng.integers(c,size=n);p=rng.integers(c,size=n)
                    with self.subTest(c=c,n=n,trial=trial):
                        a=classification_metrics(y,p,c)
                        precision,recall,f1,_=precision_recall_fscore_support(y,p,labels=np.arange(c),average='macro',zero_division=0)
                        self.assertAlmostEqual(a['accuracy'],accuracy_score(y,p))
                        self.assertAlmostEqual(a['precision_macro'],precision)
                        self.assertAlmostEqual(a['recall_macro'],recall)
                        self.assertAlmostEqual(a['f1_macro'],f1)
                        matrices=multilabel_confusion_matrix(y,p,labels=np.arange(c))
                        expected=np.mean([m[0,0]/m[0].sum() if m[0].sum() else 0. for m in matrices])
                        self.assertAlmostEqual(a['specificity_macro'],expected)
                        self.assertEqual(a['recall_macro'],a['sensitivity_macro'])

    def test_input_validation(self):
        for y,p,c in [([],[],2),([0],[0],1),([0],[2],2),([0],[-1],2),([0.],[0.],2),([0,1],[0],2)]:
            with self.subTest(y=y,p=p,c=c):
                with self.assertRaises(ValueError):classification_metrics(y,p,c)
        for prob in [[[.3,.3]], [[1.1,-.1]], [[float('nan'),0]], [[1.]], [1.,0.]]:
            with self.assertRaises(ValueError):probability_metrics(np.array([0]),prob)

    def test_probabilities_and_counts(self):
        y=np.array([0,1,1]);prob=np.array([[.9,.1],[.2,.8],[.6,.4]])
        self.assertEqual(probability_metrics(y,prob),classification_metrics(y,np.array([0,1,0]),2))
        cm,tp,tn,fp,fn=confusion_counts(y,np.array([0,1,0]),2)
        np.testing.assert_array_equal(cm,[[1,0],[1,1]])
        np.testing.assert_array_equal(tp+tn+fp+fn,[3,3])


if __name__=='__main__':unittest.main(verbosity=2)
