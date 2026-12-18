# Lung Cancer Subtype Classifier: technical report

Research and educational prototype. Trained and evaluated on one small, single-source dataset;
not externally validated and not intended for clinical diagnosis or medical decision-making.

All figures and numbers come from the project's own outputs (scripts in `src/`).

## 1. Introduction and objective

The goal is to classify non-small-cell lung carcinoma slides as **adenocarcinoma (ADENO)** or
**squamous cell carcinoma (SQUAMOUS)** from structured data: age, sex, biopsy site and the IHC
markers TTF1, Napsin A and p40. The model is meant for the **post-IHC** situation, where marker
results already exist; before staining those inputs would not be available.

- Positive class: SQUAMOUS (1), the minority class.
- Primary metric: **balanced accuracy**, because always predicting ADENO already gives 66.6%
  accuracy but only 50% balanced accuracy.
- Also tracked: SQUAMOUS recall, ADENO recall, precision, F1 (SQUAMOUS) and ROC-AUC.

## 2. Dataset and target

`IPD_LUNG 2.csv` from the India-Data platform: clinical details of H&E images, 60.8 KB,
Windows-1252 encoded.

| Property | Value |
|---|---|
| Rows | 311 slides |
| Patients | 309 (`IN Lungs-0518` and `IN Lungs-0607` each have two identical slides) |
| Columns | `slide_id`, `case_id`, `label`, `Age/Sex`, `Diagnosis`, `SITE/LOCATION`, `IHC`, `CK7`, `CK20`, `TTF1`, `Napsin A`, `p40` |
| Target | `label`: ADENO 207 (66.6%), SQUAMOUS 104 (33.4%) |

![Class distribution](../assets/class_distribution.png)

## 3. EDA findings

**Markers.** Among tested slides, the classes separate almost completely:

| Marker | Tested | % positive, ADENO | % positive, SQUAMOUS | Correlation with label |
|---|---:|---:|---:|---:|
| TTF1 | 176 | 90.6 | 4.2 | −0.82 |
| Napsin A | 170 | 85.6 | 8.9 | −0.71 |
| p40 | 139 | 2.1 | 95.3 | +0.93 |
| CK7 | 29 | 85.2 | 0.0 (of 2) | −0.53 |
| CK20 | 22 | 4.8 | 0.0 (of 1) | −0.05 |

![Marker status by class](../assets/marker_status_by_class.png)

**Missing markers depend on the class.** TTF1 is missing for 54% of SQUAMOUS slides vs 38% of
ADENO slides, and p40 for 59% vs 54%. "Not tested" therefore carries some information about
clinical workflow.

**Clinical variables.**

- Sex: 41.3% of male slides vs 15.1% of female slides are SQUAMOUS (chi-square p = 0.000013).
- Age: ADENO mean 58.6, SQUAMOUS 60.9, no clear difference (Mann-Whitney p = 0.117). The range
  is 29-85; the two 29-year-olds fall just outside the IQR fence (29.5) and are plausible.
- Site: 159 raw descriptions, 120 after lower-casing; most are lung biopsies.

![Sex by class](../assets/sex_by_class.png)

**The Diagnosis text reveals the label.** It names the subtype in all 311 rows: 207 adeno (all
ADENO), 103 squamous (all SQUAMOUS) and 1 adeno-squamous (SQUAMOUS). It is a final conclusion,
not a preliminary observation, so it cannot be a feature.

## 4. Data-quality observations

| Issue | Slides | Handling |
|---|---|---|
| IHC text present, marker columns empty | 9 (2 of them report only ALK/PD-L1) | 7 filled from the text |
| Marker values contradicting the report | 0149 (Napsin A and p40 swapped) | corrected |
| Marker value not supported by the report | 0321 (Napsin A) | set to not tested |
| Site and IHC text swapped between columns | 0594 | flagged; site treated as unknown |
| Missing site | 0603 | `other_or_unknown` |
| Biopsy outside the lungs | 0268, 0469, 0608 | flagged, kept |
| Other primary cancer in history | 7 slides | flagged, kept |
| Label contradicts markers | 0028 (SQUAMOUS with TTF1+, Napsin A+, p40−), 0163 (ADENO with p40+) | flagged, labels unchanged |
| All three markers positive | 0147 (adeno-squamous), 0158, 0552 | flagged, kept |
| Non-standard `Age/Sex` | `70 /M`, `63M` | parsed correctly |

Where both the marker column and the IHC text give a clear result, they agree for 96.4% (CK7)
to 100% (CK20, TTF1) of slides. The audit made 43 proposals; 25 values on 9 approved slides were
changed (22 never transferred from the report, 2 conflicts, 1 unsupported). The other 18,
including 7 equivocal readings, are documented but not applied. In total 20 slides carry a
quality flag. **No rows were removed and no labels were changed**, because there was no source
evidence to justify either.

## 5. Preprocessing and feature engineering

| Feature | Built from | Values (counts over 311 slides) | Missing values |
|---|---|---|---|
| `age` | `Age/Sex` | 29-85 | median imputation, then standard scaling |
| `sex` | `Age/Sex` | male 218, female 93 | `unknown` |
| `site_group` | keyword rules on `SITE/LOCATION` | lung 241, airway_hilar 45, pleura_or_lymph_node 20, other_or_unknown 5 | `other_or_unknown` |
| `site_laterality` | `SITE/LOCATION` | right 128, left 81, unspecified 102 | `unspecified` |
| `site_lobe` | `SITE/LOCATION` (only when exactly one lobe is named) | upper 75, middle 7, lower 31, unknown 198 | `unknown` |
| `ttf1_status` | `TTF1` (+ approved corrections) | positive 119, negative 64, not_tested 128 | `not_tested` |
| `napsin_a_status` | `Napsin A` | positive 110, negative 66, not_tested 135 | `not_tested` |
| `p40_status` | `p40` | positive 52, negative 95, not_tested 164 | `not_tested` |

- **Excluded:** `Diagnosis` (leakage), raw `IHC` text (used only for the audit), CK7 and CK20
  (tested on 29 and 22 slides), and `slide_id`/`case_id` (identifiers).
- **Missing markers** are a separate category. Treating them as negative would invent results.
- **Site** is reduced to a few groups, because 120 distinct texts cannot be learned from 311
  rows. The groups keep the useful distinctions: lung tissue, central airway, pleura or lymph
  node.
- **Encoding and scaling** live in an unfitted scikit-learn `ColumnTransformer` inside a
  `Pipeline` (median imputation and scaling for age; one-hot encoding with
  `handle_unknown="ignore"` for the categories). Its statistics are learned only from the
  training part of each fold.

## 6. Leakage prevention and grouped splitting

Measures against leakage:

- The `Diagnosis` text is excluded.
- Preprocessing is fitted inside each training fold, never on all data.
- Splits are grouped by `case_id`, so the duplicated patients never appear on both sides.
- The test set was locked: the loader refuses it unless `final_evaluation=True` is passed.
- Class weights for Gradient Boosting are computed from each training fold only.

`StratifiedGroupKFold` (shuffled, seed 42) was applied twice: once to hold out a test fold,
once more on the remainder to hold out a validation fold.

| Split | Slides | ADENO | SQUAMOUS | % SQUAMOUS | Patients |
|---|---:|---:|---:|---:|---:|
| Train | 200 | 135 | 65 | 32.5 | 199 |
| Validation | 50 | 32 | 18 | 36.0 | 49 |
| Test | 61 | 40 | 21 | 34.4 | 61 |

Stratification was on the label only. As a result, the test set has more slides without TTF1
(50.8% vs 38.0% in train), which matters in section 11.

A 50-slide validation set is noisy: one squamous slide moves SQUAMOUS recall by 5.6 points.
Model selection therefore used 5-fold grouped cross-validation on the 250 train + validation
slides.

## 7. Model development and configurations

Seven classifiers were compared on identical folds, each as `Pipeline(preprocessing, model)`
with default settings:

- Logistic Regression, Decision Tree, Random Forest and SVM (RBF) use
  `class_weight="balanced"` (ADENO 0.75, SQUAMOUS 1.50).
- K-Nearest Neighbors, Gaussian Naive Bayes and Gradient Boosting have no class-weight option
  and were run as standard.
- An always-ADENO baseline is included for reference.

**No neural network (MLP) was trained or evaluated** in this project.

Validation folds, mean ± standard deviation:

| Model | Balanced acc. | SQUAMOUS recall | ADENO recall | Precision | F1 | ROC-AUC | Train BA | Gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SVM (RBF) | 0.832 ± 0.041 | 0.892 | 0.772 | 0.664 | 0.760 | 0.879 | 0.877 | 0.05 |
| Logistic Regression | 0.820 ± 0.033 | 0.892 | 0.748 | 0.641 | 0.744 | 0.903 | 0.858 | 0.04 |
| Gaussian Naive Bayes | 0.784 ± 0.084 | 0.827 | 0.740 | 0.620 | 0.701 | 0.906 | 0.836 | 0.05 |
| Random Forest | 0.775 ± 0.042 | 0.675 | 0.875 | 0.735 | 0.700 | 0.887 | 0.992 | 0.22 |
| Decision Tree | 0.765 ± 0.057 | 0.702 | 0.828 | 0.684 | 0.685 | 0.767 | 0.993 | 0.23 |
| Gradient Boosting | 0.763 ± 0.019 | 0.662 | 0.863 | 0.721 | 0.684 | 0.884 | 0.958 | 0.20 |
| K-Nearest Neighbors | 0.734 ± 0.059 | 0.648 | 0.820 | 0.645 | 0.645 | 0.863 | 0.824 | 0.09 |
| Always ADENO | 0.500 | 0.000 | 1.000 | 0.000 | 0.000 | 0.500 | 0.500 | 0.00 |

![Fold-to-fold spread](../assets/model_comparison_cv.png)

What the comparison shows:

- Every model clearly beats the baseline.
- SVM and Logistic Regression lead, but the gap between them (0.012) is far smaller than the
  fold standard deviation.
- With default settings, the tree models overfit: training balanced accuracy 0.96-0.99.
- Accuracy alone would mislead. Random Forest's accuracy (0.808) is almost SVM's (0.812), yet
  it misses 27 of 83 squamous slides compared with SVM's 9.

![Train vs validation](../assets/train_vs_validation.png)

## 8. Cross-validation and hyperparameter tuning

The four best candidates were tuned with grid search on the same folds.

| Model | Search space | Combinations | Chosen |
|---|---|---:|---|
| Logistic Regression | C 0.01-10, L1/L2 | 14 | C = 0.03, L2 |
| SVM (RBF) | C 0.1-30, gamma scale/0.01-0.3 | 30 | C = 1, gamma = 0.1 |
| Random Forest | trees, depth, split/leaf size, max_features | 72 | 300 trees, max_depth 3, max_features 0.5, min_samples_split 10, min_samples_leaf 1 |
| Gradient Boosting | class weights, trees, learning rate, depth, leaf size | 108 | balanced sample weights, 100 trees, learning_rate 0.03, max_depth 2, min_samples_leaf 10 |

**How the setting was chosen.** Settings within one standard error of the best balanced
accuracy count as equivalent; among them, the one with the highest F1 (then SQUAMOUS recall)
was taken.

**Gradient Boosting class weights.** A small wrapper computes balanced sample weights inside
each training fold. Compared with no weighting, it raised balanced accuracy from 0.782 to 0.835
and SQUAMOUS recall from 0.687 to 0.891.

**Honest estimates.** A search's best score is optimistic, because it was picked on the same
folds. Nested cross-validation repeats the whole search inside each outer training part (inner
grouped 4-fold CV) and scores the choice on the outer fold.

| Model | Default CV | Tuned CV (optimistic) | Tuned, nested CV | Train−val gap: default → tuned |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.820 ± 0.033 | 0.838 ± 0.048 | **0.823 ± 0.035** | 0.04 → 0.01 |
| SVM (RBF) | 0.832 ± 0.041 | 0.841 ± 0.048 | 0.821 ± 0.039 | 0.05 → 0.02 |
| Random Forest | 0.775 ± 0.042 | 0.847 ± 0.048 | 0.814 ± 0.019 | 0.22 → 0.01 |
| Gradient Boosting | 0.763 ± 0.019 | 0.835 ± 0.047 | 0.809 ± 0.029 | 0.20 → 0.02 |

![Default vs tuned](../assets/default_vs_tuned.png)

Tuning removed the tree models' overfitting by making the trees shallow, and added 0.04-0.05 of
honest balanced accuracy. Logistic Regression and SVM barely changed. Inside the nested folds
the chosen settings varied (Logistic Regression's C ranged from 0.03 to 10), so performance is
flat across a wide range of settings. The four tuned models are statistically tied.

## 9. Final evaluation

Both selected models were refitted on all 250 development slides and saved with their
metadata and SHA-256 hashes **before** the test set was loaded. The 61 test slides were then
scored once, using the models reloaded from disk. 95% intervals come from 2,000 bootstrap
resamples.

The first run stopped on a bug in the code that labels outcomes, after the test set was loaded
but before any metric was computed or shown. After the fix, retraining produced byte-identical
model files, so the evaluated models are unaffected.

| Metric | Logistic Regression (95% CI) | Random Forest | LR nested CV |
|---|---|---:|---:|
| Balanced accuracy | **0.776** (0.682-0.862) | 0.776 | 0.823 |
| SQUAMOUS recall | 0.952 (0.842-1.000) | 0.952 | 0.915 |
| ADENO recall | 0.600 (0.444-0.750) | 0.600 | 0.730 |
| Precision (SQUAMOUS) | 0.556 (0.390-0.718) | 0.556 | 0.629 |
| F1 (SQUAMOUS) | 0.702 (0.545-0.824) | 0.702 | 0.745 |
| ROC-AUC | 0.865 (0.768-0.943) | 0.841 | 0.901 |
| Accuracy | 0.721 (0.607-0.836) | 0.721 | |

The two models made identical predictions on all 61 slides. The test balanced accuracy is 0.05
below the nested-CV estimate, but that estimate lies inside the test interval.

![ROC and PR curves](../assets/test_roc_pr_curves.png)

## 10. Confusion matrix and error analysis

![Test confusion matrices](../assets/test_confusion_matrices.png)

| Logistic Regression | Predicted ADENO | Predicted SQUAMOUS |
|---|---:|---:|
| Actual ADENO (40) | 24 | 16 |
| Actual SQUAMOUS (21) | 1 | 20 |

All 17 errors are shared by both models:

- **16 false positives.** ADENO slides predicted SQUAMOUS:
  - 15 are male patients with no marker tested;
  - 1 is 0163 (p40 positive, TTF1 and Napsin A negative), the slide flagged in preprocessing as
    a label/marker contradiction. The model followed the markers. Whether the label is right
    needs pathology review; it was not changed.
- **1 false negative.** 0027, a female patient with no markers, at probability 0.494.
- **Other flagged test slides.** 0256 (other primary cancer) and 0594 (swapped columns) were
  classified correctly.

![Predicted probabilities](../assets/test_predicted_probabilities.png)

## 11. Marker availability analysis

| Test slides | Slides | Errors | Balanced accuracy | SQUAMOUS recall | ADENO recall |
|---|---:|---:|---:|---:|---:|
| At least one marker tested | 30 | 1 | 0.976 | 1.000 | 0.952 |
| No marker tested | 31 | 16 | 0.564 | 0.917 | 0.211 |

Why the model behaves so differently:

1. **Information.** With markers the model sees the near-deterministic pattern of section 3.
   Without them it only has age (no association), sex (moderate) and site (weak).
2. **Learned behaviour.** In the development data, no-marker slides were SQUAMOUS for 50.0% of
   males (66 slides) and 16.1% of females (31 slides). Balanced class weights (SQUAMOUS 1.51,
   ADENO 0.75) turn the males' 50% into an effective 66.8%, above the 0.5 threshold. So every
   no-marker male is predicted SQUAMOUS and every no-marker female ADENO. In the test set, the
   26 no-marker males got 11 right and 15 wrong.
3. **Test composition.** 50.8% of test slides have no marker, compared with 38.8% of development
   slides. In cross-validation the same model scored 0.936 balanced accuracy with markers and
   0.668 without, so a test set with more no-marker slides is expected to score lower overall.

The API therefore adds a warning to every prediction made without marker results.

## 12. Model-selection rationale

The four tuned models are statistically tied (nested balanced accuracy 0.809-0.823), so the
choice rested on other properties. It was fixed before the test set was opened.

**Primary: Logistic Regression** (C = 0.03, L2, balanced class weights):

- highest honest SQUAMOUS recall (0.915);
- smallest overfitting gap (0.01);
- simple and interpretable: one weight per encoded feature;
- produces well-defined probabilities.

**Secondary: Random Forest** (300 trees, depth 3): the most stable fold-to-fold balanced
accuracy (SD 0.019) and a different model family. It is reported for context and available in
the API, but it does not replace the primary model.

**Not carried forward:**

- SVM: tied, but no probabilities by default and less interpretable.
- Gradient Boosting: unstable SQUAMOUS recall across folds (SD 0.121).
- The untuned models: weaker or unstable in Stage 5.

## 13. FastAPI implementation

`src/api/` serves the saved pipelines without changing them.

- **Startup.** Both models are loaded once. Each must match its recorded SHA-256 hash, the
  training feature list and the API's allowed categories, otherwise it is marked unavailable.
  The secondary model can fail without affecting the primary.
- **Validation (Pydantic).** Eight fields. `age` must be between 0 and 120. The categories must
  be exactly the ones the fitted encoders learned. Unknown fields, wrong types or invalid values
  return 422. Case and surrounding spaces are normalised. A `null` or missing marker becomes
  `not_tested`, and the response says so. `equivocal` is rejected with an explanation, because
  no equivocal results reached the training data.
- **Prediction.** Probabilities are mapped through the model's `classes_`; the label comes from
  the model's own `predict` (threshold 0.5, unchanged).
- **Warnings.** A prediction with no markers carries the reliability warning. An age outside
  29-85 carries an extrapolation warning. Every response includes the disclaimer.
- **Endpoints.** `GET /`, `GET /health` (503 when the primary model is not ready),
  `GET /model-info`, `POST /predict`, `POST /predict?model=random_forest`, plus Swagger UI at
  `/docs`.
- **Errors.** Error responses never include stack traces or file paths; details go to the
  server log.
- **Tests.** 53 tests, including: API output equals the saved pipeline's output, class mapping
  through `classes_`, models loaded once, missing and tampered model files.

![Swagger UI](../assets/swagger_ui.png)

## 14. Reproducibility

- **Seed and versions.** One random seed (42) for splits, cross-validation, models and the
  bootstrap. Library versions are pinned (`requirements.txt`). scikit-learn must be 1.7.2 to
  load the saved models.
- **Pipeline order.**

  ```bash
  python src/eda.py                       # figures and EDA tables
  python src/run_preprocessing.py         # audit, corrections, features
  python src/run_splitting.py             # grouped split
  python src/run_model_development.py     # 7 models, 5-fold CV
  python src/run_tuning.py                # grid search + nested CV (~2 min)
  python src/run_final_evaluation.py      # final fit, single test evaluation
  python src/analyse_marker_availability.py
  ```

  Every script prints automated checks (`[PASS] ...`) and saves a text report. Re-running the
  EDA, preprocessing and splitting steps reproduces their data files and tables byte for byte.
- **Saved models.** `models/final_*.joblib` hold the full pipelines (preprocessing + model).
  Their metadata records hyperparameters, seed, features, class mapping, threshold,
  training-data hashes and library versions.
- **Tests.** 125 pytest tests. Most need the original CSV; the API and run-log tests run
  without it.

## 15. Limitations and future improvements

**Limitations**

- **Small, single-source data.** 311 slides; the test set has 61, so the test balanced accuracy
  has a wide interval (0.68-0.86). There is no external validation.
- **No markers, poor predictions.** With no markers the model is close to chance and follows a
  sex-based pattern.
- **Post-IHC design.** The strongest inputs are the standard diagnostic stains, so the model
  mostly reproduces the known marker pattern.
- **Workflow effects.** "Not tested" partly reflects workflow (squamous slides were tested
  less often), which may not transfer to other hospitals.
- **Class-weighting trade-off.** Balanced weights favour SQUAMOUS recall over ADENO recall,
  most visibly when markers are missing.
- **Open data issues.** 18 audit proposals were not applied, and the flagged labels (e.g. 0163)
  were not reviewed by a pathologist.
- **Equivocal markers** cannot be used.
- **Images not used.** The H&E images themselves were not part of the model.

**Future improvements**

- Add a neural-network (MLP) baseline to the cross-validated comparison. It must be evaluated
  on the development folds only, because the current test set has already been used.
- Validate on data from other sites, with a fresh test set.
- Review the flagged labels and the pending audit items with a pathologist.
- Revisit the no-marker case, for example with a separate model or calibrated thresholds,
  validated on new data.
- Collect equivocal marker results so they can be modelled.

Research and educational prototype; not a clinically validated diagnostic system.
