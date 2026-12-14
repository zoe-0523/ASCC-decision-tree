import unittest
import json,re,tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from comparison_tables import validate_results,best_and_second,build_tables,dataset_equal_seed_means
from six_metrics import METRICS
from study_contract import ALGORITHMS, REFERENCE_ONLY_ALGORITHMS, require_algorithms


class TableGuards(unittest.TestCase):
    def test_pdf_contains_six_pages_with_all_96_mean_sd_cells_each(self):
        # Deliberate layout fixture, deleted after the test. Never experimental data.
        import pymupdf
        datasets=[f'D{i:02}' for i in range(1,16)]
        frame=pd.DataFrame([dict(dataset=d,model=m,repeat=r,
             **{key:.5+.01*r+.001*i+.0001*j for key in METRICS})
             for j,d in enumerate(datasets,1) for i,m in enumerate(ALGORITHMS) for r in range(3)])
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);csv=root/'layout_fixture.csv';inventory=root/'inventory.json'
            frame.to_csv(csv,index=False);inventory.write_text(json.dumps([{'dataset':d} for d in datasets]))
            path=build_tables(csv,inventory,root/'tables')
            with pymupdf.open(path) as document:
                self.assertEqual(len(document),6)
                for page in document:
                    text=page.get_text()
                    self.assertEqual(len(re.findall(r'\d\.\d{3}\s*±\s*\d\.\d{3}',text)),96)
                    for model in ALGORITHMS:self.assertIn(model,text)
            cells=pd.read_csv(root/'tables/requested_models_table_cells.csv')
            self.assertEqual(len(cells),540)
            np.testing.assert_allclose(cells['std'],.01,rtol=0,atol=1e-12)
            averages=pd.read_csv(root/'tables/requested_models_average_summary.csv')
            seeds=pd.read_csv(root/'tables/requested_models_average_seed_results.csv')
            self.assertEqual(len(averages),36);self.assertEqual(len(seeds),108)
            np.testing.assert_allclose(averages['std'],.01,rtol=0,atol=1e-12)
            self.assertTrue((averages.statistical_repeats==3).all())

    def test_average_sd_uses_paired_seed_means_instead_of_mean_dataset_sd(self):
        # Dataset changes mostly cancel within each seed; averaging dataset
        # SDs would be .01, whereas the correctly paired SD is .01/15.
        frame=pd.DataFrame([dict(dataset=f'd{i}',model=m,repeat=r,
                           f1_macro=.5+.01*(r-1)*(-1)**i)
                           for m in ALGORITHMS for r in range(3) for i in range(15)])
        seed_means=dataset_equal_seed_means(frame,'f1_macro')
        for model in ALGORITHMS:
            values=seed_means[seed_means.model==model].mean_over_datasets.to_numpy()
            self.assertAlmostEqual(float(values.mean()),.5)
            self.assertAlmostEqual(float(values.std(ddof=1)),.01/15)
            self.assertNotAlmostEqual(float(values.std(ddof=1)),.01)

    def test_requested_scope_keeps_six_models_and_rejects_reference_only_methods(self):
        self.assertEqual(ALGORITHMS, ('ASCC','EWDT','AHDT','CCFDT','ID3','C4.5'))
        self.assertEqual(REFERENCE_ONLY_ALGORITHMS, ('NRDT','Ze-VNDT'))
        require_algorithms(ALGORITHMS,complete=True)
        for name in ['NRDT','Ze-VNDT','RandomForest','ExtraTrees']:
            with self.subTest(name=name),self.assertRaisesRegex(ValueError,'Outside'):
                require_algorithms([name])

    def test_complete_six_model_cohort_and_excluded_column(self):
        datasets=[f'D{i:02}' for i in range(1,16)]
        frame=pd.DataFrame([dict(dataset=d,model=m,repeat=r,**{k:.5 for k in METRICS})
                            for d in datasets for m in ALGORITHMS for r in range(3)])
        self.assertEqual(len(validate_results(frame,datasets)),270)
        bad=frame.copy();bad.loc[bad.model=='AHDT','model']='RandomForest'
        with self.assertRaisesRegex(ValueError,'Incomplete'):validate_results(bad,datasets)

    def test_partial_results_never_become_empty_requested_model_tables(self):
        frame=pd.DataFrame([dict(dataset='D01',model='ASCC',repeat=0,**{k:.5 for k in METRICS})])
        with self.assertRaisesRegex(ValueError,'Incomplete'):validate_results(frame,[f'D{i:02}' for i in range(1,16)])

    def test_duplicate_results_are_rejected(self):
        row=dict(dataset='D01',model='ASCC',repeat=0,**{k:.5 for k in METRICS})
        with self.assertRaisesRegex(ValueError,'duplicate'):validate_results(pd.DataFrame([row,row]),[f'D{i:02}' for i in range(1,16)])

    def test_ties_use_unrounded_values(self):
        first,second=best_and_second([.80044,.80043,.7,.7,.6,.5])
        np.testing.assert_array_equal(np.flatnonzero(first),[0]);np.testing.assert_array_equal(np.flatnonzero(second),[1])
        first,second=best_and_second([.8,.8,.7,.7,.6,.5])
        np.testing.assert_array_equal(np.flatnonzero(first),[0,1]);np.testing.assert_array_equal(np.flatnonzero(second),[2,3])
        first,second=best_and_second([.8]*6)
        self.assertTrue(first.all());self.assertFalse(second.any())


if __name__=='__main__':unittest.main(verbosity=2)
