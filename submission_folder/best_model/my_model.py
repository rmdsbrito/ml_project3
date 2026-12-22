import pickle
from pathlib import Path
import sys

import numpy as np

# Ensure sibling utils.py can be imported regardless of working directory
_DIR = Path(__file__).resolve().parent
if str(_DIR) not in sys.path:
    sys.path.insert(0, str(_DIR))

from utils import aplicar_preprocessamento, build_X


def load_model(model_path):
    """Return the fitted predictor and plain numerical state."""
    with open(model_path, "rb") as f:
        artifact = pickle.load(f)
    return artifact


def predict(model, day_and_lag_features_df):
    """Return a finite NumPy array with shape (1,) and class label in {0, 1, 2, 3}."""
    # Work on a shallow copy so the caller's DataFrame is never modified
    df = day_and_lag_features_df.copy()

    X = build_X(df)
    clusters = df["spatial_cluster"].to_numpy()
    seasons = df["Season"].astype(str).to_numpy()

    # Characterisitics of the model (choices made)
    estado = {
        "option": model["option"],
        "medianas": model["medianas"],
        "medianas_season": model["medianas_season"],
        "medianas_season_cluster": model["medianas_season_cluster"],
        "mu": model["mu"],
        "sd": model["sd"],
    }

    X_proc = aplicar_preprocessamento(X, clusters, seasons, estado)
    probs = model["model"].predict_proba(X_proc)
    pesos = np.asarray(model.get("pesos_prob", np.ones(probs.shape[1])), dtype=float)
    pred = np.argmax(probs * pesos, axis=1)

    # Guarantee finite integer output with shape (1,) in {0, 1, 2, 3}
    y_hat = np.asarray(pred, dtype=int).reshape(-1)[:1]
    y_hat = np.clip(y_hat, 0, 3)
    return y_hat