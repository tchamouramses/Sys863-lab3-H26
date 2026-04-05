import lightgbm as lgb
import numpy as np

from config import GRID_POINTS


def encode_value(col: str, raw: str, meta: dict) -> float:
    """Convert a user-supplied value to the numeric encoding the model expects."""
    encoders = meta.get("cat_encoders", {})
    if col in encoders:
        classes = encoders[col]
        if raw not in classes:
            raise ValueError(
                f"Invalid value '{raw}' for field '{col}'. "
                f"Valid values: {classes}"
            )
        return float(classes.index(raw))
    try:
        return float(raw)
    except (ValueError, TypeError):
        raise ValueError(f"Field '{col}' expects a number, got: {raw!r}")


def build_conditions(body: dict, meta: dict) -> dict[str, float]:
    """Build a numeric conditions dict; fill missing context fields with dataset mean."""
    decision_vars = set(meta["decision_vars"])
    conditions: dict[str, float] = {}
    for col in meta["feature_cols"]:
        if col in decision_vars:
            continue
        if col in body:
            conditions[col] = encode_value(col, str(body[col]), meta)
        else:
            conditions[col] = meta["feature_stats"][col]["mean"]
    return conditions


def optimise(
    booster: lgb.Booster,
    meta: dict,
    conditions: dict[str, float],
    grid_points: int = GRID_POINTS,
) -> tuple[dict, float]:
    """
    Grid-search over (fertilizer_usage × irrigation_frequency) and return
    the combination that maximises predicted water_usage_efficiency.
    """
    dv = meta["decision_vars"]
    stats = meta["feature_stats"]
    feature_cols = meta["feature_cols"]

    axes: dict[str, np.ndarray] = {}
    for var in dv:
        lo, hi = stats[var]["min"], stats[var]["max"]
        axes[var] = (
            np.arange(int(lo), int(hi) + 1, dtype=float)
            if stats[var]["is_integer"]
            else np.linspace(lo, hi, grid_points)
        )

    g_fert, g_irrig = np.meshgrid(axes[dv[0]], axes[dv[1]])
    n_points = g_fert.size

    columns = []
    for col in feature_cols:
        if col == dv[0]:
            columns.append(g_fert.ravel())
        elif col == dv[1]:
            columns.append(g_irrig.ravel())
        else:
            columns.append(np.full(n_points, conditions[col]))

    preds_flat = booster.predict(np.column_stack(columns))
    best_idx = int(np.argmax(preds_flat))

    best_vals = {
        dv[0]: float(g_fert.ravel()[best_idx]),
        dv[1]: float(g_irrig.ravel()[best_idx]),
    }
    return best_vals, float(preds_flat[best_idx])
