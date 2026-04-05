"""
Train a LightGBM surrogate model to predict water_usage_efficiency.

The model learns how fertilizer_usage and irrigation_frequency interact with
all other field conditions to produce water usage efficiency.  Once trained,
recommend.py can query it to find the (fertilizer, irrigation) pair that
maximises efficiency for a given set of field conditions.

Usage
-----
Full retrain (default):
    .\.cursor\local\python.cmd lgbm_surrogate\train_model.py
    .\.cursor\local\python.cmd lgbm_surrogate\train_model.py --data data\Crop_recommendationV2.csv

Warm-start (adds trees on top of existing model using the full dataset):
    .\.cursor\local\python.cmd lgbm_surrogate\train_model.py --warm-start
"""

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score
from sklearn.preprocessing import LabelEncoder

# ── constants ────────────────────────────────────────────────────────────────

TARGET = "water_usage_efficiency"
DECISION_VARS = ["fertilizer_usage", "irrigation_frequency"]

DEFAULT_DATA = "data/Crop_recommendationV2.csv"
DEFAULT_MODEL = "lgbm_surrogate/model.lgb"
DEFAULT_META = "lgbm_surrogate/model_meta.json"


# ── helpers ──────────────────────────────────────────────────────────────────

def load_and_encode(csv_path: Path) -> tuple[pd.DataFrame, dict]:
    """Load CSV and label-encode any text columns.  Returns (df, encoders)."""
    df = pd.read_csv(csv_path)

    encoders: dict[str, list] = {}
    for col in df.select_dtypes(include=["object"]).columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le.classes_.tolist()

    return df, encoders


def _is_integer_column(series: pd.Series) -> bool:
    """True when every value is a whole number (e.g. irrigation_frequency)."""
    return bool((series == series.round()).all())


def build_meta(df: pd.DataFrame, encoders: dict, feature_cols: list) -> dict:
    """Collect column statistics used by recommend.py at inference time."""
    feature_stats: dict[str, dict] = {}
    for col in feature_cols:
        feature_stats[col] = {
            "mean": float(df[col].mean()),
            "min": float(df[col].min()),
            "max": float(df[col].max()),
            "is_integer": _is_integer_column(df[col]),
        }

    target_stats = {
        "min": float(df[TARGET].min()),
        "max": float(df[TARGET].max()),
        "mean": float(df[TARGET].mean()),
    }

    return {
        "feature_cols": feature_cols,
        "decision_vars": DECISION_VARS,
        "target": TARGET,
        "cat_encoders": encoders,
        "feature_stats": feature_stats,
        "target_stats": target_stats,
        "n_training_rows": len(df),
    }


# ── main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a surrogate model to predict water_usage_efficiency."
    )
    parser.add_argument(
        "--data", default=DEFAULT_DATA, help="CSV data file (default: %(default)s)"
    )
    parser.add_argument(
        "--model-out", default=DEFAULT_MODEL, help="Output model path (default: %(default)s)"
    )
    parser.add_argument(
        "--meta-out", default=DEFAULT_META, help="Output metadata JSON path (default: %(default)s)"
    )
    parser.add_argument(
        "--warm-start",
        action="store_true",
        help="Add trees on top of an existing saved model instead of retraining from scratch",
    )
    parser.add_argument(
        "--n-estimators", type=int, default=500, help="Number of boosting trees (default: 500)"
    )
    parser.add_argument(
        "--cv-folds",
        type=int,
        default=5,
        help="Cross-validation folds for held-out evaluation; 0 skips CV (default: 5)",
    )
    args = parser.parse_args()

    data_path = Path(args.data)
    model_path = Path(args.model_out)
    meta_path = Path(args.meta_out)

    # ── load data ────────────────────────────────────────────────────────────
    print(f"Loading data from {data_path} ...")
    df, encoders = load_and_encode(data_path)
    print(f"  {len(df):,} rows · {len(df.columns)} columns")

    if TARGET not in df.columns:
        raise ValueError(f"Target column '{TARGET}' not found in {data_path}")

    feature_cols = [c for c in df.columns if c != TARGET]
    X_df = df[feature_cols]   # keep as DataFrame so sklearn preserves feature names
    X = X_df.values
    y = df[TARGET].values

    meta = build_meta(df, encoders, feature_cols)

    # ── model hyperparameters ────────────────────────────────────────────────
    model_params = dict(
        n_estimators=args.n_estimators,
        learning_rate=0.05,
        num_leaves=63,
        min_child_samples=20,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )

    # ── cross-validation ─────────────────────────────────────────────────────
    if args.cv_folds > 1:
        print(f"\nRunning {args.cv_folds}-fold cross-validation ...")
        kf = KFold(n_splits=args.cv_folds, shuffle=True, random_state=42)
        cv_model = lgb.LGBMRegressor(**model_params)

        r2_scores = cross_val_score(cv_model, X_df, y, cv=kf, scoring="r2")
        rmse_scores = np.sqrt(
            -cross_val_score(cv_model, X_df, y, cv=kf, scoring="neg_mean_squared_error")
        )
        r2_mean = r2_scores.mean()
        print(f"  R²  : {r2_mean:.4f} +/- {r2_scores.std():.4f}")
        print(f"  RMSE: {rmse_scores.mean():.4f} +/- {rmse_scores.std():.4f}")
        if r2_mean < 0.1:
            print(
                "\n  [!] Low CV R2 detected. This often means the target variable\n"
                "      has weak correlation with the input features in this dataset.\n"
                "      Recommendations will improve significantly once real measured\n"
                "      field data (with genuine causal relationships) is used for training."
            )

    # ── train on full dataset ────────────────────────────────────────────────
    init_model = None
    if args.warm_start:
        if model_path.exists():
            print(f"\nWarm-start: extending model from {model_path} ...")
            init_model = str(model_path)
        else:
            print(f"Warning: --warm-start requested but {model_path} not found — doing full retrain.")

    print("\nFitting final model on full dataset ...")
    model = lgb.LGBMRegressor(**model_params)
    fit_kwargs: dict = {}
    if init_model:
        fit_kwargs["init_model"] = init_model
    model.fit(X_df, y, **fit_kwargs)

    # In-sample sanity check
    y_pred = model.predict(X_df)
    print(f"  In-sample R²  : {r2_score(y, y_pred):.4f}")
    print(f"  In-sample RMSE: {np.sqrt(mean_squared_error(y, y_pred)):.4f}")

    # ── feature importance ───────────────────────────────────────────────────
    importances = sorted(
        zip(feature_cols, model.feature_importances_), key=lambda x: -x[1]
    )
    print("\nTop 10 feature importances (split gain):")
    for name, imp in importances[:10]:
        print(f"  {imp:7.0f}  {name}")

    # ── save ─────────────────────────────────────────────────────────────────
    model_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    model.booster_.save_model(str(model_path))
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"\nModel saved    -> {model_path}")
    print(f"Metadata saved -> {meta_path}")
    print(f"\nRun recommend.py to get optimised fertilizer / irrigation recommendations.")


if __name__ == "__main__":
    main()
