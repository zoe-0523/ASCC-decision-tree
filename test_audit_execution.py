import unittest
import numpy as np
from audit_execution import join_oof, check_split, independently_score,check_same_growth,complete_experiment_groups,check_locked_splits,check_tuning
from study_contract import require_algorithms, ALGORITHMS,ABLATIONS,CONTROLS


class AuditTests(unittest.TestCase):
    def rows(self):
        y = np.array([0, 1, 0, 1, 0, 1])
        probability = np.array([[.9, .1], [.8, .2], [.7, .3], [.4, .6], [.2, .8], [.1, .9]])
        indices = [[0, 1], [2], [3], [4], [5]]
        rows = [dict(execution='R01', model='ASCC', repeat=0, fold=f, test_indices=i,
                     y_true=y[i].tolist(), probabilities=probability[i].tolist()) for f, i in enumerate(indices)]
        return rows, y, probability

    def test_oof_joins_unequal_folds_before_scoring(self):
        rows, y, expected = self.rows()
        actual, scores = join_oof(rows[::-1], y, 2)
        np.testing.assert_array_equal(actual, expected)
        self.assertAlmostEqual(scores['accuracy'], 4 / 6)
        fold_mean = np.mean([independently_score(r['y_true'], r['probabilities'])['accuracy'] for r in rows])
        self.assertNotAlmostEqual(scores['accuracy'], fold_mean)

    def test_duplicate_missing_and_mixed_executions_rejected(self):
        rows, y, _ = self.rows()
        for kind in ['duplicate', 'missing', 'mixed', 'class_order', 'label_order']:
            import copy
            bad = copy.deepcopy(rows)
            if kind == 'duplicate': bad[4]['fold'] = 3
            if kind == 'missing': bad.pop()
            if kind == 'mixed': bad[0]['execution'] = 'R04'
            if kind == 'class_order': bad[0]['probabilities'][0].append(0.)
            if kind == 'label_order': bad[0]['y_true'] = bad[0]['y_true'][::-1]
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                join_oof(bad, y, 2)

    def test_train_validation_test_boundaries(self):
        split = dict(train=[0, 1, 2], test=[3], inner=[dict(train=[1, 2], validation=[0]),
                     dict(train=[0, 2], validation=[1]), dict(train=[0, 1], validation=[2])])
        check_split(split, 4)
        split['inner'][1]['validation'] = [3]
        with self.assertRaises(ValueError):check_split(split, 4)

    def test_ensemble_and_incomplete_formal_comparisons_rejected(self):
        require_algorithms(ALGORITHMS, complete=True)
        for names in [('RandomForest',), ('ExtraTrees',), ('ASCC', 'ASCC'), ('CART',)]:
            with self.assertRaises(ValueError): require_algorithms(names)
        with self.assertRaises(ValueError):require_algorithms(('ASCC',), complete=True)

    def test_same_counts_but_different_growth_membership_rejected(self):
        from sklearn.model_selection import train_test_split
        y=np.tile([0,1],10);train=np.arange(16)
        split=dict(train=train.tolist(),seed=123,fold=2)
        growth,held=train_test_split(np.arange(16),test_size=.2,stratify=y[train],random_state=125)
        main=dict(params={'max_depth':3},growth_n=len(growth),pruning_n=len(held))
        row=dict(**main,seed=125,growth_indices_local=growth.tolist(),validation_indices_local=held.tolist(),
                 validation_holdout_n=len(held));row['pruning_n']=0
        check_same_growth(row,main,split,y)
        # Swapping one sample preserves both counts, but invalidates the control.
        row['growth_indices_local'][0],row['validation_indices_local'][0]=held[0].item(),growth[0].item()
        with self.assertRaises(ValueError):check_same_growth(row,main,split,y)

    def test_total_group_count_cannot_hide_missing_ablation(self):
        keys={('main' if m in {'ASCC','ID3','C4.5'} else 'literature',m,r) for m in ALGORITHMS for r in range(3)}
        keys.update(('ablation',v,r) for v in ABLATIONS for r in range(3))
        keys.update(('pruning_control',v,r) for v in CONTROLS for r in range(3))
        complete_experiment_groups(keys)
        keys.remove(('ablation','no_energy',2));keys.add(('ablation','unknown_variant',2))
        with self.assertRaises(ValueError):complete_experiment_groups(keys)

    def test_different_but_valid_partition_rejected_by_original_seeds(self):
        from sklearn.model_selection import StratifiedKFold
        y=np.tile(np.arange(3),15);X=np.zeros((len(y),1));splits=[]
        for repeat,seed in enumerate([20261124,20261125,20261126]):
            for fold,(tr,te) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed).split(X,y)):
                inner=[dict(train=tr[a].tolist(),validation=tr[b].tolist()) for a,b in StratifiedKFold(3,shuffle=True,random_state=seed+fold+100).split(X[tr],y[tr])]
                splits.append(dict(repeat=repeat,seed=seed,fold=fold,train=tr.tolist(),test=te.tolist(),inner=inner))
        check_locked_splits(splits,y)
        splits[0]['seed']+=1
        with self.assertRaises(ValueError):check_locked_splits(splits,y)

    def test_incorrect_best_tie_or_tuning_mean_rejected(self):
        grid=[dict(max_depth=d,min_samples_leaf=l) for d in [3,5] for l in [1,2]]
        row=dict(model='ASCC',params=grid[0],tuning=[dict(params=g,inner_scores=[.5,.5,.5],mean=.5) for g in grid])
        check_tuning(row);row['params']=grid[1]
        with self.assertRaises(ValueError):check_tuning(row)
        row['params']=grid[0];row['tuning'][0]['mean']=.6
        with self.assertRaises(ValueError):check_tuning(row)


if __name__ == '__main__':unittest.main()
