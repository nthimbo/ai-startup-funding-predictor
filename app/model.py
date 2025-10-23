import pickle, os
from typing import Any
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "model", "xgb_model.pkl")
_model = None
def load_model() -> Any:
    global _model
    if _model is None:
        with open(MODEL_PATH, "rb") as f:
            _model = pickle.load(f)
    return _model
