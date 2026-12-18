# Deployment (Render, free)

Live: <https://lung-cancer-api-jo47.onrender.com/docs>

## Steps

1. Stop tracking the patient data, then push:
   ```bash
   git rm --cached "IPD_LUNG 2.csv" "IPD_LUNG 2 sample.csv"
   git add .
   git commit -m "Deploy"
   git push
   ```
2. On Render: **New → Blueprint** → select the repo. It reads `render.yaml`.
3. Check: `curl <your-url>/health` should return `"status":"ok"`.

To redeploy, use **Manual Deploy → Deploy latest commit**.

## Settings (if creating the service manually)

| Setting | Value |
|---|---|
| Build | `pip install -r requirements.txt` |
| Start | `uvicorn src.api.main:app --host 0.0.0.0 --port $PORT` |
| Python | `3.10.12` (from `.python-version`) |
| Health check | `/health` |

## Troubleshooting

| Problem | Fix |
|---|---|
| scipy / `gfortran` build error | Python version must be 3.10.12 |
| `/health` returns 503 | `models/*.joblib` missing or changed |
| First request is slow | Free tier sleeps when idle; normal |
