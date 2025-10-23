# AI Startup Funding Predictor

An API that predicts **funding success probability** for early-stage startups and explains key drivers.

## Objectives
- Predict funding success using ML.
- Help founders assess readiness.
- Enable accelerators/investors to screen startups.
- Showcase deployment with interpretability, API, and Docker.

## System Modules
- `app/model.py` — load trained model
- `app/preprocess.py` — JSON → DataFrame transforms
- `app/explain.py` — SHAP placeholder
- `app/main.py` — FastAPI endpoints: `/health`, `/predict`, `/predict_batch`, `/explain`
- `model/xgb_model.pkl` — demo sklearn pipeline (replace with your XGBoost)
- `data/sample_startups.json` — sample inputs
- `Dockerfile`, `requirements.txt`

## Run locally
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
# open http://127.0.0.1:8000/docs
```

## Deploy with Docker
```bash
docker build -t funding-api .
docker run -p 8000:8000 funding-api
```

> Note: demo model trained on synthetic data. Replace with your own model for production.
