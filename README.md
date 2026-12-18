# Lung Cancer Subtype Classifier

Predicts **ADENO** vs **SQUAMOUS** lung cancer from age, sex, biopsy site and three IHC markers
(TTF1, Napsin A, p40). Served with FastAPI.

**Live API:** <https://lung-cancer-api-jo47.onrender.com/docs>



![Confusion matrices](assets/test_confusion_matrices.png)

## Summary

- **Data:** 311 slides, 309 patients. ADENO 207, SQUAMOUS 104.
- **Excluded:** `Diagnosis` (it states the answer) and IDs. Missing markers = `not_tested`, never negative.
- **Split:** train 200 / validation 50 / test 61, grouped by patient.
- **Models:** 7 classifiers, 5-fold grouped CV, top 4 tuned.
- **Chosen:** Logistic Regression (C = 0.03, L2), picked before the test set was opened.

| Test set (61 slides) | Value |
|---|---:|
| Balanced accuracy | 0.776 |
| SQUAMOUS recall | 0.952 |
| ADENO recall | 0.600 |
| ROC-AUC | 0.865 |

With markers: 29/30 correct. Without markers: 15/31, so the API returns a warning in that case.

## Run

```bash
python3.10 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/python -m pytest -q
.venv/bin/uvicorn src.api.main:app --reload    # http://127.0.0.1:8000/docs
```

## API

| Endpoint | Purpose |
|---|---|
| `GET /health` | model status |
| `GET /model-info` | features and allowed values |
| `POST /predict` | Logistic Regression (`?model=random_forest` for the secondary model) |

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{
  "age": 62, "sex": "male", "site_group": "lung", "site_laterality": "right",
  "site_lobe": "upper", "ttf1_status": "negative", "napsin_a_status": "not_tested",
  "p40_status": "positive"}'
# -> {"prediction": "SQUAMOUS", "probabilities": {"ADENO": 0.25, "SQUAMOUS": 0.75}, ...}
```

Markers: `positive`, `negative` or `not_tested`.

More: [technical report](reports/final_project_report.md) · [deployment](DEPLOYMENT.md)
