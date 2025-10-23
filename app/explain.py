# Placeholder for SHAP explanation.
# To use SHAP with this pipeline, install shap and implement a LinearExplainer
# over the logistic regression using the transformed features.
import numpy as np
def shap_values(model, X):
    try:
        from sklearn.pipeline import Pipeline
        Xt = model.named_steps["prep"].transform(X) if isinstance(model, Pipeline) else X
        return np.zeros((Xt.shape[0], Xt.shape[1]))
    except Exception:
        return np.zeros((X.shape[0], 1))
