"""Locked scope of the user's current single-decision-tree comparison.

This supersedes the ensemble baseline list in the historical proposal.
Software executions repeat identical statistical splits; they are not
additional independent cross-validation repetitions.
"""
ALGORITHMS = ('ASCC', 'EWDT', 'AHDT', 'CCFDT', 'ID3', 'C4.5')
REFERENCE_ONLY_ALGORITHMS = ('NRDT', 'Ze-VNDT')
EXCLUDED_ALGORITHMS = ('RandomForest', 'ExtraTrees')
METRICS = ('accuracy', 'precision_macro', 'recall_macro', 'f1_macro',
           'specificity_macro', 'sensitivity_macro')
# Four actual software executions required on 2026-12-04.
# Added R03/R04 originate from separate fresh training, with an explicit provenance map.
EXECUTIONS = ('R01', 'R02', 'R03', 'R04')
CV_REPEATS = 3
OUTER_FOLDS = 5
INNER_FOLDS = 3
DATASETS = 15
PRIMARY_METRIC = 'f1_macro'
ABLATIONS = ('no_energy','node_local','fixed_conductance','hard_route','no_complexity','no_pruning')
CONTROLS = ('no_pruning_same_growth','hard_route_no_pruning_same_growth')


def require_algorithms(names, complete=False):
    names = tuple(names)
    if len(names) != len(set(names)):
        raise ValueError('Duplicate algorithm names')
    unknown = set(names) - set(ALGORITHMS)
    if unknown:
        raise ValueError(f'Outside the single-tree comparison: {sorted(unknown)}')
    if complete and set(names) != set(ALGORITHMS):
        raise ValueError(f'Missing algorithms: {sorted(set(ALGORITHMS) - set(names))}')
    return names
