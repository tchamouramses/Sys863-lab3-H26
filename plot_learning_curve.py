"""
Generate training diagnostic plots for the LightGBM surrogate model.

Two figures are produced and saved to disk:
  1. learning_curve.png  – R² / RMSE vs. training-set size (bias-variance view)
  2. boost_curve.png     – RMSE per boosting iteration on train vs. validation split

Usage
-----
    .\.cursor\local\python.cmd lgbm_surrogate\plot_learning_curve.py
    .\.cursor\local\python.cmd lgbm_surrogate\plot_learning_curve.py --data data\Crop_recommendationV2.csv --cv-folds 5
"""

import argparse
from pathlib import Path

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import learning_curve, train_test_split
from sklearn.preprocessing import LabelEncoder

# ── constants ─────────────────────────────────────────────────────────────────

TARGET = "water_usage_efficiency"
DEFAULT_DATA = "data/Crop_recommendationV2.csv"

LGBM_PARAMS = dict(
    n_estimators=500,
    learning_rate=0.05,
    num_leaves=63,
    min_child_samples=20,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=-1,
    verbose=-1,
)

# ── helpers ───────────────────────────────────────────────────────────────────


def load_and_encode(csv_path: Path) -> tuple[pd.DataFrame, list[str]]:
    df = pd.read_csv(csv_path)
    for col in df.select_dtypes(include=["object", "str"]).columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
    feature_cols = [c for c in df.columns if c != TARGET]
    return df, feature_cols


# ── plot 1: learning curve (score vs. training-set size) ─────────────────────


def plot_learning_curve(df: pd.DataFrame, feature_cols: list[str], cv: int, out: Path) -> None:
    print(f"Computing learning curve ({cv}-fold CV, ~7 train-size steps) ...")
    X = df[feature_cols]
    y = df[TARGET].values

    train_sizes = np.linspace(0.10, 1.0, 7)

    train_sizes_abs, train_scores, val_scores = learning_curve(
        lgb.LGBMRegressor(**LGBM_PARAMS),
        X,
        y,
        cv=cv,
        train_sizes=train_sizes,
        scoring="r2",
        n_jobs=-1,
        shuffle=True,
        random_state=42,
    )

    train_mean = train_scores.mean(axis=1)
    train_std  = train_scores.std(axis=1)
    val_mean   = val_scores.mean(axis=1)
    val_std    = val_scores.std(axis=1)

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(train_sizes_abs, train_mean, "o-", color="#2196F3", label="Training R²")
    ax.fill_between(
        train_sizes_abs,
        train_mean - train_std,
        train_mean + train_std,
        alpha=0.15,
        color="#2196F3",
    )

    ax.plot(train_sizes_abs, val_mean, "o-", color="#FF5722", label=f"CV validation R² ({cv}-fold)")
    ax.fill_between(
        train_sizes_abs,
        val_mean - val_std,
        val_mean + val_std,
        alpha=0.15,
        color="#FF5722",
    )

    ax.set_xlabel("Training set size (samples)", fontsize=12)
    ax.set_ylabel("R²", fontsize=12)
    ax.set_title("Learning Curve – LightGBM surrogate\n(target: water_usage_efficiency)", fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.set_ylim(bottom=min(val_mean.min() - 0.05, -0.05))

    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  Saved -> {out}")


# ── plot 2: boosting iteration curve (train vs. val RMSE per tree) ────────────


def plot_boost_curve(df: pd.DataFrame, feature_cols: list[str], out: Path) -> None:
    print("Computing boosting iteration curve (80/20 split) ...")
    X = df[feature_cols]
    y = df[TARGET].values

    X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.20, random_state=42)

    callbacks = [lgb.record_evaluation(evals_result := {}), lgb.log_evaluation(period=-1)]

    model = lgb.LGBMRegressor(**LGBM_PARAMS)
    model.fit(
        X_tr,
        y_tr,
        eval_set=[(X_tr, y_tr), (X_val, y_val)],
        eval_names=["train", "validation"],
        eval_metric="rmse",
        callbacks=callbacks,
    )

    iterations   = np.arange(1, len(evals_result["train"]["rmse"]) + 1)
    train_rmse   = np.array(evals_result["train"]["rmse"])
    val_rmse     = np.array(evals_result["validation"]["rmse"])

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(iterations, train_rmse, color="#2196F3", linewidth=1.5, label="Train RMSE")
    ax.plot(iterations, val_rmse,   color="#FF5722", linewidth=1.5, label="Validation RMSE (20 % hold-out)")

    best_iter = int(np.argmin(val_rmse)) + 1
    ax.axvline(best_iter, color="grey", linestyle="--", linewidth=1, label=f"Best iteration ({best_iter})")

    ax.set_xlabel("Boosting iteration (number of trees)", fontsize=12)
    ax.set_ylabel("RMSE", fontsize=12)
    ax.set_title("Boosting Iteration Curve – LightGBM surrogate\n(target: water_usage_efficiency)", fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.5)

    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  Saved -> {out}")


# ── entry point ───────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot training diagnostics for the surrogate model.")
    parser.add_argument("--data",     default=DEFAULT_DATA, help="CSV data file (default: %(default)s)")
    parser.add_argument("--cv-folds", type=int, default=5,  help="CV folds for learning curve (default: 5)")
    parser.add_argument("--out-dir",  default=".",           help="Directory to write PNG files (default: .)")
    args = parser.parse_args()

    data_path = Path(args.data)
    out_dir   = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {data_path} ...")
    df, feature_cols = load_and_encode(data_path)
    print(f"  {len(df):,} rows x {len(feature_cols)} features\n")

    plot_learning_curve(df, feature_cols, cv=args.cv_folds, out=out_dir / "learning_curve.png")
    print()
    plot_boost_curve(df, feature_cols, out=out_dir / "boost_curve.png")

    print("\nDone. Open learning_curve.png and boost_curve.png to inspect the plots.")


if __name__ == "__main__":
    main()
