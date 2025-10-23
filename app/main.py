from fastapi import FastAPI
from pydantic import BaseModel, Field
from typing import List, Dict, Any
import numpy as np
from app.preprocess import to_dataframe, to_dataframe_batch
from app.model import load_model
from app.explain import shap_values

app = FastAPI(title="AI Startup Funding Predictor", version="1.0.0")
model = load_model()

class Startup(BaseModel):
    sector: str = Field(..., example="fintech")
    stage: str = Field(..., example="seed")
    region: str = Field(..., example="africa")
    team_size: int = Field(..., ge=1, le=100)
    mrr_usd: float = Field(..., ge=0)
    growth_rate_pct: float = Field(..., ge=-100, le=300)
    burn_usd: float = Field(..., ge=0)
    runway_months: int = Field(..., ge=0, le=60)
    pitch_quality: int = Field(..., ge=1, le=5)

class BatchRequest(BaseModel):
    items: List[Startup]

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict_one(item: Startup) -> Dict[str, Any]:
    X = to_dataframe(item.dict())
    proba = float(model.predict_proba(X)[:,1][0])
    label = int(proba >= 0.5)
    return {"probability": proba, "will_raise": label}

@app.post("/predict_batch")
def predict_batch(req: BatchRequest) -> Dict[str, Any]:
    X = to_dataframe_batch([i.dict() for i in req.items])
    probas = model.predict_proba(X)[:,1]
    labels = (probas >= 0.5).astype(int)
    return {"probabilities": probas.tolist(), "labels": labels.tolist()}

@app.post("/explain")
def explain(item: Startup) -> Dict[str, Any]:
    X = to_dataframe(item.dict())
    sv = shap_values(model, X)
    imp = np.abs(sv).mean(axis=0).tolist()
    return {"shap_values_summary": imp[:50]}
