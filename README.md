# ASCC — Adaptive Current-Conserving Decision Tree

Reference implementation for the paper *面向高维小样本分类的自适应电流守恒决策树*
(Adaptive Current-Conserving Decision Tree for High-Dimensional Small-Sample Classification).

ASCC is a single decision tree for high-dimensional, small-sample classification. It updates
inherited feature weights (conductance) by local entropy gain, distributes each sample's
probability mass to the two children in complementary proportions, and prunes bottom-up
using validation negative log-likelihood. At prediction time it aggregates class
distributions over all leaves weighted by path probability.

## Repository contents

| File | Role |
|---|---|
| `ascc_dt.py` | Core ASCC model: conductance update, soft routing, NLL pruning, full-leaf inference |
| `ccfdt.py`, `ewdt.py`, `ahdt.py`, `nominal_id3.py`, `research_models.py` | Baseline decision trees |
| `run_research.py`, `run_study.py`, `run_ascc_experiments.py` | Experiment drivers (nested CV, repeated seeds) |
| `paired_statistics.py` | Friedman / Holm / Nemenyi / Iman–Davenport corrections |
| `six_metrics.py`, `classification_diagnostics.py` | Metrics and diagnostic utilities |
| `test_*.py` | Unit and regression tests |
| `requirements.txt` | Python dependencies |

## Installation

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Some baselines (Weka J48) require Java and the Weka jar. The jar is **not** included in this
repository because of its size; install Weka separately and set `WEKA_JAR` to its path.

## Data

The 15 benchmark datasets used in the paper are **not distributed with this repository**.
They are public gene-expression / high-dimensional benchmarks; see the paper's dataset
section for the exact file list and sources. Each input file stores features as columns and
the class label in the last column. The accompanying engineering package records file names,
class counts and SHA-256 checksums for reproducibility.

## Reproducibility

Experiments use nested cross-validation with three outer seeds. Configurations for all six
methods, the pruning controls and the ablation variants are fixed in the source. All
classification statistics in the paper are computed on execution R01; R02–R04 are used for
verification.

## License

Released for academic use. Please cite the corresponding paper if you use this code.
