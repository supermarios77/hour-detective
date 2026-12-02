from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from lightgbm import Booster
from xgboost import XGBRegressor

from features import engineer_features, prepare_for_model_family

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT_PATH = BASE_DIR / "test.csv"
DEFAULT_MODELS_DIR = BASE_DIR / "models"
DEFAULT_OUTPUT_PATH = BASE_DIR / "predictions.csv"
ID_COL = "project_id"


def load_metadata(models_dir: Path) -> Dict[str, object]:
    """Load training metadata, ensemble weights, and feature ordering."""
    metadata_path = models_dir / "metadata.json"
    with open(metadata_path, "r", encoding="utf-8") as f:
        return json.load(f)


def predict_folds(
    X_base: pd.DataFrame,
    models_dir: Path,
    n_splits: int,
    feature_cols: List[str],
    cat_cols_catboost: List[str],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run n-fold inference for LightGBM, CatBoost, and XGBoost on log1p scale."""
    n_rows = len(X_base)
    pred_lgb = np.zeros(n_rows, dtype=float)
    pred_cat = np.zeros(n_rows, dtype=float)
    pred_xgb = np.zeros(n_rows, dtype=float)

    X_lgb, _ = prepare_for_model_family(X_base, "lgb", feature_cols)
    X_xgb, _ = prepare_for_model_family(X_base, "xgb", feature_cols)
    X_cat, _ = prepare_for_model_family(X_base, "catboost", feature_cols)
    cat_indices = [X_cat.columns.get_loc(c) for c in cat_cols_catboost if c in X_cat.columns]

    for fold in range(n_splits):
        booster = Booster(model_file=str(models_dir / f"lgb_fold{fold}.txt"))
        pred_lgb += booster.predict(X_lgb) / n_splits

        cat_model = CatBoostRegressor()
        cat_model.load_model(str(models_dir / f"cat_fold{fold}.cbm"))
        test_pool = Pool(X_cat, cat_features=cat_indices)
        pred_cat += cat_model.predict(test_pool) / n_splits

        xgb_model = XGBRegressor()
        xgb_model.load_model(str(models_dir / f"xgb_fold{fold}.json"))
        pred_xgb += xgb_model.predict(X_xgb) / n_splits

    return pred_lgb, pred_cat, pred_xgb


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for inference input, models directory, and output path."""
    parser = argparse.ArgumentParser(description="Generate predictions for Hour Detective.")
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help="Path to input test.csv (default: test.csv next to predict.py).",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=DEFAULT_MODELS_DIR,
        help="Directory containing trained fold models and metadata.json.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Path to write predictions CSV (default: predictions.csv next to predict.py).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metadata = load_metadata(args.models_dir)

    n_splits = int(metadata["n_splits"])
    max_hours = float(metadata["max_hours"])
    weights = metadata["weights"]
    feature_cols: List[str] = list(metadata["feature_columns"])
    cat_cols_catboost: List[str] = list(metadata["catboost_cat_cols"])

    df = pd.read_csv(args.input)
    ids = df[ID_COL] if ID_COL in df.columns else pd.Series(np.arange(len(df)), name=ID_COL)

    X_base = engineer_features(df)
    pred_lgb, pred_cat, pred_xgb = predict_folds(
        X_base=X_base,
        models_dir=args.models_dir,
        n_splits=n_splits,
        feature_cols=feature_cols,
        cat_cols_catboost=cat_cols_catboost,
    )

    blended_log = (
        float(weights["lgb"]) * pred_lgb
        + float(weights["cat"]) * pred_cat
        + float(weights["xgb"]) * pred_xgb
    )
    final_hours = np.clip(np.expm1(blended_log), 0.0, max_hours)

    predictions = pd.DataFrame(
        {
            ID_COL: ids,
            "hours_spent": final_hours,
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.output, index=False)
    print(f"Saved {len(predictions)} predictions to {args.output}")


if __name__ == "__main__":
    main()