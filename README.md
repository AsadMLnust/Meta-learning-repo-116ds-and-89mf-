# Meta-learning-repo-116ds-and-89mf

Complete, reproducible pipeline for the paper
**"Algorithm Recommendation for Healthcare using Meta-Learning: A Multi-Dimensional Perspective."**

This repository consolidates the full study — data preprocessing, meta-feature
extraction, base-level evaluation, multi-label meta-target construction, and the
ML-KNN meta-learner — over **116 healthcare datasets** and **89 meta-features**.

---

## Contents

| File | Stage | Description |
|------|-------|-------------|
| `Preprocessing.py` | 0 | Cleans the raw healthcare datasets (encoding, basic cleaning) used by all later stages. |
| `MetaFeatures-of-Datasets.py` | 1 | Extracts **89 PyMFE meta-features** per dataset → meta-feature matrix. |
| `MetaFeatures_Catalog.xlsx` | 1 | Catalog of all 89 meta-features grouped by category, with descriptions. |
| `Code-of-Run-Algoirthm.py` | 2 | Runs the **17-algorithm portfolio** on every dataset using **stratified 5-fold CV**; records Accuracy, AUROC, Sensitivity, Specificity, Precision (t=0.5), runtime, and ARR (α=0.05). |
| `Friedman-test-learn_Dataset.py` | 3 | Applies **Friedman + Holm post-hoc (α=0.05)** per measure to build the **binary multi-label learning datasets** (one per evaluation measure). |
| `MLKNN.py` | 4 | Trains the **Multi-Label k-Nearest Neighbours (ML-KNN)** meta-learner; selects *k* by CV over {3,5,7,9} (best **k = 5**); reports **Hit Rate** and **Recommendation Accuracy**. |
| `variance_results.csv` | — | Per-dataset fold-variance / stability analysis of base-level results. |
| `Medical datasets.pdf` | — | Index of the 116 datasets (name, source, #instances, #features, #classes). |

---

## Pipeline overview

The framework runs in four stages; each consumes the output of the previous one.

**Stage 0 — Preprocessing** (`Preprocessing.py`)
Produces the cleaned per-dataset CSV files used throughout.

**Stage 1 — Meta-feature extraction** (`MetaFeatures-of-Datasets.py`)
Computes 89 PyMFE meta-features per dataset, spanning simple (17), statistical (7),
information-theoretic (8), model-based (17), landmarking (10), data-complexity (22:
feature-overlap, neighbourhood, linearity, dimensionality, class-balance, network),
and runtime/efficiency (8) descriptors. See `MetaFeatures_Catalog.xlsx` for the full list.

**Stage 2 — Base-level evaluation** (`Code-of-Run-Algoirthm.py`)
Evaluates the 17-algorithm portfolio on each dataset with stratified 5-fold
cross-validation. Feature scaling is applied per fold only to the scale-sensitive
learners (SMO/SVM, KStar). Produces one performance summary matrix per measure plus
ARR (α = 0.05).

**Stage 3 — Multi-label meta-target construction** (`Friedman-test-learn_Dataset.py`)
For each measure, transforms the performance matrix into a binary multi-label target:
the Friedman test followed by the Holm post-hoc procedure (α = 0.05) marks every
algorithm statistically indistinguishable from the best on a dataset as `1`. Produces
the per-measure learning datasets (89 meta-features + 17 binary labels per dataset).

**Stage 4 — Meta-learning** (`MLKNN.py`)
Trains an ML-KNN meta-learner per measure. The neighbourhood size *k* is selected by
5-fold cross-validation over k ∈ {3,5,7,9} (best: **k = 5**), with evaluation on a
held-out 20% test split. Reports Hit Rate and Recommendation Accuracy.

---

## Reproducing the results

```bash
# install dependencies
pip install numpy pandas scikit-learn scikit-multilearn pymfe scipy matplotlib seaborn openpyxl

# Stage 0: preprocess raw datasets
python Preprocessing.py

# Stage 1: extract 89 meta-features
python MetaFeatures-of-Datasets.py

# Stage 2: base-level evaluation (17 algorithms, stratified 5-fold CV)
python Code-of-Run-Algoirthm.py

# Stage 3: build multi-label learning datasets (Friedman + Holm, alpha=0.05)
python Friedman-test-learn_Dataset.py

# Stage 4: train + evaluate the ML-KNN meta-learner (k selected over {3,5,7,9})
python MLKNN.py
```

> Set the dataset root path at the top of `Code-of-Run-Algoirthm.py` (and any other
> script with a hard-coded path) to point to your local copy of the datasets before running.

---

## Method summary

- **Datasets:** 116 healthcare tabular classification datasets (UCI, Kaggle, OpenML, KEEL),
  de-duplicated via content-based hashing. Index in `Medical datasets.pdf`.
- **Algorithms (17):** probabilistic (Naive Bayes, BayesNet), instance-based (KStar),
  rule-based (JRip, PART), tree-based (J48, Random Tree, Random Forest), and ensembles
  (Bagging, AdaBoost variants). Implemented in Python (scikit-learn).
- **Meta-features (89):** extracted with PyMFE.
- **Evaluation measures (5):** Accuracy, AUROC, Sensitivity, Specificity, Precision —
  each modelled as a separate meta-target (multi-dimensional, measure-specific).
- **Meta-learner:** ML-KNN (k = 5, selected by CV).
- **Reference baseline:** Adjusted Ratio of Ratios (ARR), α = 0.05.

---

## Related repositories

- Datasets: https://github.com/AsadMLnust/Medical-tabular-Datasets-
- Meta-features: https://github.com/AsadMLnust/metafeatures

---

## Citation

```bibtex
@inproceedings{asad_healthcare_metalearning,
  title     = {Algorithm Recommendation for Healthcare using Meta-Learning: A Multi-Dimensional Perspective},
  author    = {Asad, Muhammad and Santos, Mois\'es and Soares, Carlos and Khan, Irfan},
  year      = {2026}
}
```
