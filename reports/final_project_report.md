# Technical report



## 1. Data

`IPD_LUNG 2.csv`: 311 slides, 309 patients. Target `label`: ADENO 207 (66.6%), SQUAMOUS 104 (33.4%).

![Class distribution](../assets/class_distribution.png)

## 2. Key findings

- Markers separate the classes: p40 is positive in 95% of tested SQUAMOUS slides, TTF1 in 91% of tested ADENO slides.
- 43–55% of marker results are missing.
- Sex matters (41% of male slides are SQUAMOUS vs 15% of female slides); age does not.
- `Diagnosis` names the subtype in every row → leakage → excluded.

![Marker status by class](../assets/marker_status_by_class.png)

## 3. Preprocessing

- 8 features: `age`, `sex`, `site_group`, `site_laterality`, `site_lobe`, `ttf1_status`, `napsin_a_status`, `p40_status`.
- Missing marker → `not_tested` (never negative).
- CK7/CK20 dropped (too few tested).
- 25 marker values on 9 slides were corrected from the IHC text, all logged.
- 20 slides flagged. No rows were removed and no labels were changed.
- Imputation, scaling and encoding are fitted inside training folds only.

## 4. Split

Grouped by patient, stratified by label, seed 42.

| Split | Slides | ADENO | SQUAMOUS |
|---|---:|---:|---:|
| Train | 200 | 135 | 65 |
| Validation | 50 | 32 | 18 |
| Test | 61 | 40 | 21 |

## 5. Models

5-fold grouped CV on 250 slides. Metric: balanced accuracy.

| Model | Default | Tuned (nested CV) |
|---|---:|---:|
| Logistic Regression | 0.820 | **0.823** |
| SVM (RBF) | 0.832 | 0.821 |
| Random Forest | 0.775 | 0.814 |
| Gradient Boosting | 0.763 | 0.809 |
| Gaussian Naive Bayes | 0.784 | – |
| Decision Tree | 0.765 | – |
| KNN | 0.734 | – |

- The tuned models are tied; tuning mainly fixed tree overfitting.
- **Chosen:** Logistic Regression (C = 0.03, L2). It had the highest squamous recall and the smallest overfitting gap.
- **Secondary:** Random Forest (300 trees, depth 3).
- No MLP was trained.

## 6. Test results (61 slides, evaluated once)

| Metric | Logistic Regression |
|---|---:|
| Balanced accuracy | 0.776 (95% CI 0.68–0.86) |
| SQUAMOUS recall | 0.952 |
| ADENO recall | 0.600 |
| F1 | 0.702 |
| ROC-AUC | 0.865 |

![Confusion matrices](../assets/test_confusion_matrices.png)

| Test slides | Correct |
|---|---:|
| At least one marker | 29 / 30 |
| No markers | 15 / 31 |

Without markers the model relies on sex and predicts every male as SQUAMOUS: 15 of the 17 errors are no-marker males.

## 7. API

FastAPI with Pydantic validation (invalid input → 422). It adds a warning when no markers are given.
Live at <https://lung-cancer-api-jo47.onrender.com/docs>.

## 8. Limitations

- Small, single-source data; no external validation.
- Unreliable without markers.
- Equivocal markers not supported.
- H&E images not used.
