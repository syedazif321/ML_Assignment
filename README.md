# Lung Cancer Subtype Classifier

Predicts whether a lung biopsy slide is **adenocarcinoma (ADENO)** or **squamous cell carcinoma
(SQUAMOUS)** from age, sex, biopsy site and three immunohistochemistry (IHC) markers: TTF1,
Napsin A and p40. The model is trained on 311 annotated slides and served through a small
FastAPI service. The project covers the whole workflow: exploration, leakage-aware feature
engineering, patient-grouped validation, model comparison and tuning, a one-time test
evaluation, and deployment.


## Preview

| Class balance | IHC markers by class |
|---|---|
| ![Class distribution](assets/class_distribution.png) | ![Marker status by class](assets/marker_status_by_class.png) |

| Cross-validated model comparison | Test-set confusion matrices |
|---|---|
| ![Model comparison](assets/model_comparison_cv.png) | ![Confusion matrices](assets/test_confusion_matrices.png) |

![Swagger UI](assets/swagger_ui.png)

## Dataset

- **Source:** India-Data platform (`IPD_LUNG` clinical details of H&E images).
- **Size:** 311 slides from 309 patients (two patients have two identical slides).
- **Target:** `label`, ADENO 207 (66.6%) vs SQUAMOUS 104 (33.4%). Binary classification,
  with SQUAMOUS as the positive class.
- **Model inputs (8):** `age`, `sex`, `site_group`, `site_laterality`, `site_lobe`,
  `ttf1_status`, `napsin_a_status`, `p40_status`.

The dataset and all patient-level outputs are not part of this repository.

## Approach

1. **Exploration.** Markers separate the classes strongly (p40 is positive in 95% of tested
   squamous slides, TTF1 in 91% of tested adeno slides). Sex is associated with the subtype;
   age is not. 43-55% of marker results are missing, more often for squamous slides.
2. **Leakage control.** The free-text `Diagnosis` names the subtype in every row, so it is
   excluded. A missing marker is encoded as `not_tested`, never as negative.
3. **Features.** `Age/Sex` is split into two features; 120 distinct site descriptions are
   grouped into site, side and lobe. Marker columns were checked against the IHC report text,
   and 25 clearly supported values on 9 slides were corrected (all changes logged).
4. **Splitting.** Train 200 / validation 50 / test 61 slides, stratified by label and grouped
   by patient. The test set stayed locked until the end.
5. **Models.** Seven scikit-learn classifiers, each in a pipeline with its preprocessing,
   compared with patient-grouped 5-fold cross-validation on the 250 development slides.
   Class weights handle the 2:1 imbalance. Primary metric: balanced accuracy.
6. **Tuning and selection.** The four best candidates were tuned with small grid searches and
   checked with nested cross-validation. Logistic Regression (C = 0.03, L2) was chosen before
   the test set was opened; a tuned Random Forest is kept as a secondary model.

## Results

**Cross-validation** (250 slides, 5 grouped folds, balanced accuracy, mean ± std):

| Model | Default settings | Tuned (nested CV) | SQUAMOUS recall (default) |
|---|---:|---:|---:|
| Logistic Regression | 0.820 ± 0.033 | **0.823 ± 0.035** | 0.892 |
| SVM (RBF) | 0.832 ± 0.041 | 0.821 ± 0.039 | 0.892 |
| Random Forest | 0.775 ± 0.042 | 0.814 ± 0.019 | 0.675 |
| Gradient Boosting | 0.763 ± 0.019 | 0.809 ± 0.029 | 0.662 |
| Gaussian Naive Bayes | 0.784 ± 0.084 | not tuned | 0.827 |
| Decision Tree | 0.765 ± 0.057 | not tuned | 0.702 |
| K-Nearest Neighbors | 0.734 ± 0.059 | not tuned | 0.648 |
| Always ADENO (baseline) | 0.500 | | 0.000 |

The tuned models are statistically tied; tuning mainly removed the tree models' overfitting.

**Final test set** (61 held-out slides, evaluated once, Logistic Regression):

| Balanced accuracy | SQUAMOUS recall | ADENO recall | Precision | F1 | ROC-AUC |
|---:|---:|---:|---:|---:|---:|
| **0.776** (95% CI 0.68-0.86) | 0.952 (20/21) | 0.600 (24/40) | 0.556 | 0.702 | 0.865 |

**Marker availability matters.** With at least one IHC marker, 29 of 30 test slides were
classified correctly; with no markers, only 15 of 31. Without markers the model falls back on
sex and calls most male patients SQUAMOUS. The API returns a warning in that case. Details are
in the [technical report](reports/final_project_report.md).

## Running locally

Python 3.10:

```bash
python3.10 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/python -m pytest -q                        # tests
.venv/bin/uvicorn src.api.main:app --reload          #  http://127.0.0.1:8000
```

`requirements.txt` holds only what the API needs; `requirements-dev.txt` adds plotting and test
tools. Re-running the training pipeline (`src/run_*.py`, see the report) needs the original
CSV, which is not included. Without it, only the API and run-log tests can run.

## API

Interactive documentation: <http://127.0.0.1:8000/docs> when the service is running.

| Endpoint | Description |
|---|---|
| `GET /health` | `200` when the primary model is loaded, otherwise `503` |
| `GET /model-info` | models, classes, input features and allowed values |
| `POST /predict` | prediction with Logistic Regression |
| `POST /predict?model=random_forest` | prediction with the secondary model |

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{
  "age": 62, "sex": "male", "site_group": "lung", "site_laterality": "right",
  "site_lobe": "upper", "ttf1_status": "negative", "napsin_a_status": "negative",
  "p40_status": "positive"}'
```

```json
{
  "prediction": "SQUAMOUS",
  "probabilities": {"ADENO": 0.2238, "SQUAMOUS": 0.7762},
  "model": "Logistic Regression",
  "model_key": "logistic_regression",
  "input_used": {"age": 62.0, "sex": "male", "site_group": "lung", "site_laterality": "right",
                 "site_lobe": "upper", "ttf1_status": "negative",
                 "napsin_a_status": "negative", "p40_status": "positive"},
  "warnings": [],
  "disclaimer": "prototype."
}
```

Marker values are `positive`, `negative` or `not_tested`; a `null` or missing marker is treated
as `not_tested`, never as negative. Invalid input returns `422` with the reason.

## Deployment

The repository includes a [render.yaml](render.yaml) for a free Render web service. Push the
repository to GitHub, then in Render choose **New → Blueprint** and select it. Render installs
`requirements.txt` and runs `uvicorn src.api.main:app --host 0.0.0.0 --port $PORT`. Step-by-step
instructions: [DEPLOYMENT.md](DEPLOYMENT.md).

## Project structure

```
├── src/
│   ├── api/                    FastAPI app: main, schemas, predictor, settings
│   ├── eda.py                  exploratory analysis and figures
│   ├── run_preprocessing.py    cleaning, marker audit, feature table
│   ├── run_splitting.py        grouped train / validation / test split
│   ├── run_model_development.py, run_tuning.py, run_final_evaluation.py
│   └── ...                     modules used by these scripts
├── models/                     final pipelines (.joblib) and metadata
├── tests/                      pytest suite
├── reports/final_project_report.md
├── assets/                     figures used in the documentation
├── render.yaml, DEPLOYMENT.md
└── requirements.txt, requirements-dev.txt, pyproject.toml
```

## Limitations

- 311 slides from a single source; the test set has only 61 slides, and there is no external
  validation.
- Predictions without IHC markers are unreliable and largely driven by sex.
- Markers are the main signal, so the model mostly reproduces the standard marker pattern.
- Equivocal marker results cannot be used: none were present in the training data.
- Only scikit-learn's classical models were compared; no neural network was trained.

