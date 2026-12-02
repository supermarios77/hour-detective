from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd 
from catboost import CatBoostRegressor, Pool
from lightgbm import LGBRegressor
from scipy.optimize import minimize
from sklearn.metrics import root_mean_squared_log_error
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBRegressor

from features import engineer_features, prepare_for_model_family

DATA_PATH = Path("data/train.csv")
MODELS_DIR = Path("models")
MAX_HOURS = 140.7
N_SPLITS = 5
SEED = 36

def postprocess_predictions(log_preds: np.ndarray) -> np.ndarray:
    """Convert log1p predictions back to hours_spent and clip to [0.0, 140.7]"""
    preds = np.expm1(log_preds)
    return np.clip(preds, 0.0, MAX_HOURS)

def compute_rmsle(y_true_hours: np.ndarray, log_preds: np.ndarry) -> float:
    """Evaluate RMSLE on original scale after inverse transform and clipping."""
    y_pred_hours = postprocess_predictions(log_preds)
    return float(root_mean_squared_log_error(y_true_hours, y_pred_hours))

def find_best_weights(oof_matrix: np.ndarray, y_true_hours: np.ndarray) -> np.ndarray:
    """Find non-negative weights summing to 1 that minimize OOF RMSLE."""
    n_models = oof_matrix.shape[1]
    init_weights = np.full(n_models, 1.0 / n_models)
    bounds = [(0.0, 1.0)] * n_models
    constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}

    def objective(weights: np.ndarray) -> float:
        blended_log = oof_matrix @ weights
        return compute_rmsle(y_true_hours, blended_log)

    res = minimize(
        objective,
        x0=init_weights,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
    )
    if res.success:
        weights = np.clip(res.x, 0.0, 1.0)
        return weights / np.sum(weights)
    return init_weights