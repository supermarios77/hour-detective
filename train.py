from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd 
from catboost import CatBoostRegressor, Pool
from lightgbm import LGBMRegressor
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

def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PATH)
    y_hours = df["hours_spent"].astype(float).to_numpy()
    y_log = np.log1p(y_hours)
    strata = df["hours_bucket"].astype(str)

    X_base = engineer_features(df)
    feature_cols: List[str] = list(X_base.columns)

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    oof_lgb = np.zeros(len(df), dtype=float)
    oof_cat = np.zeros(len(df), dtype=float)
    oof_xgb = np.zeros(len(df), dtype=float)

    imp_lgb = np.zeros(len(feature_cols), dtype=float)
    imp_cat = np.zeros(len(feature_cols), dtype=float)
    imp_xgb = np.zeros(len(feature_cols), dtype=float)

    X_lgb_all, _ = prepare_for_model_family(X_base, "lgb", feature_cols)
    X_xgb_all, _ = prepare_for_model_family(X_base, "xgb", feature_cols)
    X_cat_all, cat_cols_catboost = prepare_for_model_family(X_base, "catboost", feature_cols)
    cat_indices = [X_cat_all.columns.get_loc(c) for c in cat_cols_catboost]

    for fold, (train_idx, val_idx) in enumerate(skf.split(X_base, strata)):
        y_tr, y_va = y_log[train_idx], y_log[val_idx]

        # 1. LightGBM
        lgb_model = LGBMRegressor(
            objective="regression",
            metric="rmse",
            n_estimators=1500,
            learning_rate=0.03,
            num_leaves=31,
            subsample_for_bin=50000,
            colsample_bytree=0.8,
            subsample=0.8,
            subsample_freq=1,
            min_child_samples=25,
            reg_alpha=0.1,
            reg_lambda=1.0,
            n_jobs=-1,
            random_state=SEED + fold,
            verbose=-1,
        )
        lgb_model.fit(
            X_lgb_all.iloc[train_idx],
            y_tr,
            eval_set=[(X_lgb_all.iloc[val_idx], y_va)],
            callbacks=[],
        )
        oof_lgb[val_idx] = lgb_model.predict(X_lgb_all.iloc[val_idx])
        imp_lgb += lgb_model.feature_importances_ / N_SPLITS
        lgb_model.booster_.save_model(str(MODELS_DIR / f"lgb_fold{fold}.txt"))

        # 2. CatBoost
        tr_pool = Pool(X_cat_all.iloc[train_idx], y_tr, cat_features=cat_indices)
        va_pool = Pool(X_cat_all.iloc[val_idx], y_va, cat_features=cat_indices)
        cat_model = CatBoostRegressor(
            loss_function="RMSE",
            eval_metric="RMSE",
            iterations=2000,
            learning_rate=0.035,
            depth=6,
            l2_leaf_reg=5.0,
            random_seed=SEED + fold,
            thread_count=-1,
            verbose=0,
        )
        cat_model.fit(tr_pool, eval_set=va_pool, early_stopping_rounds=100, verbose=False)
        oof_cat[val_idx] = cat_model.predict(va_pool)
        imp_cat += cat_model.get_feature_importance() / N_SPLITS
        cat_model.save_model(str(MODELS_DIR / f"cat_fold{fold}.cbm"))

        # 3. XGBoost
        xgb_model = XGBRegressor(
            objective="reg:squarederror",
            eval_metric="rmse",
            n_estimators=1500,
            learning_rate=0.03,
            max_depth=5,
            colsample_bytree=0.8,
            subsample=0.8,
            min_child_weight=10,
            reg_alpha=0.1,
            reg_lambda=1.5,
            tree_method="hist",
            enable_categorical=True,
            n_jobs=-1,
            random_state=SEED + fold,
        )
        xgb_model.fit(
            X_xgb_all.iloc[train_idx],
            y_tr,
            eval_set=[(X_xgb_all.iloc[val_idx], y_va)],
            verbose=False,
        )
        oof_xgb[val_idx] = xgb_model.predict(X_xgb_all.iloc[val_idx])
        imp_xgb += xgb_model.feature_importances_ / N_SPLITS
        xgb_model.save_model(str(MODELS_DIR / f"xgb_fold{fold}.json"))  

    score_lgb = compute_rmsle(y_hours, oof_lgb)
    score_cat = compute_rmsle(y_hours, oof_cat)
    score_xgb = compute_rmsle(y_hours, oof_xgb)

    oof_matrix = np.column_stack([oof_lgb, oof_cat, oof_xgb])
    best_weights = find_best_weights(oof_matrix, y_hours)
    oof_blend_log = oof_matrix @ best_weights
    score_blend = compute_rmsle(y_hours, oof_blend_log)

    print("\n=== 5-Fold Out-of-Fold RMSLE ===")
    print(f"LightGBM : {score_lgb:.5f}")
    print(f"CatBoost : {score_cat:.5f}")
    print(f"XGBoost  : {score_xgb:.5f}")
    print(
        f"Ensemble : {score_blend:.5f} "
        f"(weights -> LGB: {best_weights[0]:.3f}, CAT: {best_weights[1]:.3f}, XGB: {best_weights[2]:.3f})"
    )

    norm_lgb = imp_lgb / (imp_lgb.sum() + 1e-12)
    norm_cat = imp_cat / (imp_cat.sum() + 1e-12)
    norm_xgb = imp_xgb / (imp_xgb.sum() + 1e-12)
    avg_imp = (
        best_weights[0] * norm_lgb + best_weights[1] * norm_cat + best_weights[2] * norm_xgb
    )

    imp_df = pd.DataFrame(
        {
            "feature": feature_cols,
            "avg_importance": avg_imp,
            "lgb_norm": norm_lgb,
            "cat_norm": norm_cat,
            "xgb_norm": norm_xgb,
        }
    ).sort_values("avg_importance", ascending=False)

    print("\n=== Top 20 Most Important Features ===")
    print(imp_df.head(20).to_string(index=False))

    metadata: Dict[str, object] = {
        "n_splits": N_SPLITS,
        "max_hours": MAX_HOURS,
        "weights": {
            "lgb": float(best_weights[0]),
            "cat": float(best_weights[1]),
            "xgb": float(best_weights[2]),
        },
        "oof_rmsle": {
            "lgb": score_lgb,
            "cat": score_cat,
            "xgb": score_xgb,
            "ensemble": score_blend,
        },
        "feature_columns": feature_cols,
        "catboost_cat_cols": cat_cols_catboost,
    }
    with open(MODELS_DIR / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)


if __name__ == "__main__":
    main()