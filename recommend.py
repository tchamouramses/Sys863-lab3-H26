"""
Given a set of field conditions, find the fertilizer_usage and
irrigation_frequency values that maximise predicted water_usage_efficiency.

The model must be trained first:
    .\.cursor\local\python.cmd lgbm_surrogate\train_model.py

Usage — interactive (prompts for each field condition):
    .\.cursor\local\python.cmd lgbm_surrogate\recommend.py

Usage — JSON file (useful for batch/scripted queries):
    .\.cursor\local\python.cmd lgbm_surrogate\recommend.py --conditions conditions.json

Usage — inline flags (specify only the fields you know; rest use dataset means):
    .\.cursor\local\python.cmd lgbm_surrogate\recommend.py --label rice --temperature 23.5 --ph 6.8

The optimizer does a full grid search over the (fertilizer_usage ×
irrigation_frequency) space and returns the combination with the highest
predicted water_usage_efficiency.
"""

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np

DEFAULT_MODEL = "lgbm_surrogate/model.lgb"
DEFAULT_META = "lgbm_surrogate/model_meta.json"
FERTILIZER_GRID_POINTS = 60   # resolution for the continuous axis


# ── model loading ─────────────────────────────────────────────────────────────

def load_model_and_meta(model_path: Path, meta_path: Path):
    booster = lgb.Booster(model_file=str(model_path))
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    return booster, meta


# ── encoding ──────────────────────────────────────────────────────────────────

def encode_value(col: str, raw: str, meta: dict) -> float:
    """Convert a user-supplied string to the numeric value the model expects."""
    encoders = meta.get("cat_encoders", {})
    if col in encoders:
        classes = encoders[col]
        if raw not in classes:
            raise ValueError(
                f"Unknown category '{raw}' for column '{col}'.\n"
                f"  Valid values: {classes}"
            )
        return float(classes.index(raw))
    return float(raw)


def default_for(col: str, meta: dict) -> float:
    return meta["feature_stats"][col]["mean"]


# ── condition collection ──────────────────────────────────────────────────────

def conditions_from_interactive(meta: dict) -> dict:
    """Prompt the user for each context variable.  Enter = use dataset mean."""
    decision_vars = set(meta["decision_vars"])
    encoders = meta.get("cat_encoders", {})
    stats = meta["feature_stats"]

    print("\nEnter field conditions (press Enter to accept the dataset mean):\n")
    conditions: dict[str, float] = {}

    for col in meta["feature_cols"]:
        if col in decision_vars:
            continue  # these are optimised automatically

        stat = stats[col]
        mean_val = stat["mean"]

        if col in encoders:
            classes = encoders[col]
            default_label = classes[min(round(mean_val), len(classes) - 1)]
            prompt = f"  {col}  options={classes}  [default: {default_label}]: "
            raw = input(prompt).strip() or default_label
            conditions[col] = encode_value(col, raw, meta)
        elif stat["is_integer"]:
            prompt = (
                f"  {col}  range=[{int(stat['min'])}-{int(stat['max'])}]"
                f"  [default: {int(round(mean_val))}]: "
            )
            raw = input(prompt).strip()
            conditions[col] = float(int(raw)) if raw else round(mean_val)
        else:
            prompt = (
                f"  {col}  range=[{stat['min']:.2f}-{stat['max']:.2f}]"
                f"  [default: {mean_val:.4f}]: "
            )
            raw = input(prompt).strip()
            conditions[col] = float(raw) if raw else mean_val

    return conditions


def conditions_from_json(json_path: Path, meta: dict) -> dict:
    with open(json_path, encoding="utf-8") as f:
        raw = json.load(f)
    decision_vars = set(meta["decision_vars"])
    conditions: dict[str, float] = {}
    for col in meta["feature_cols"]:
        if col in decision_vars:
            continue
        if col in raw:
            conditions[col] = encode_value(col, str(raw[col]), meta)
        else:
            conditions[col] = default_for(col, meta)
    return conditions


def conditions_from_flags(flags: dict, meta: dict) -> dict:
    """Build a conditions dict from --key value CLI flags; fill missing with means."""
    decision_vars = set(meta["decision_vars"])
    conditions: dict[str, float] = {}
    for col in meta["feature_cols"]:
        if col in decision_vars:
            continue
        if col in flags:
            conditions[col] = encode_value(col, flags[col], meta)
        else:
            conditions[col] = default_for(col, meta)
    return conditions


# ── optimisation ──────────────────────────────────────────────────────────────

def optimise(
    booster: lgb.Booster,
    meta: dict,
    conditions: dict,
    grid_points: int = FERTILIZER_GRID_POINTS,
) -> tuple[dict, float, np.ndarray, np.ndarray, np.ndarray]:
    """
    Grid-search over (fertilizer_usage × irrigation_frequency).

    Returns
    -------
    best_vals   : dict mapping each decision variable to its optimal value
    best_pred   : predicted water_usage_efficiency at the optimum
    preds_grid  : 2-D array of predictions (rows=irrigation, cols=fertilizer)
    fert_axis   : 1-D array of fertilizer values used
    irrig_axis  : 1-D array of irrigation values used
    """
    dv = meta["decision_vars"]          # [fertilizer_usage, irrigation_frequency]
    stats = meta["feature_stats"]
    feature_cols = meta["feature_cols"]

    # Build per-variable search axes
    axes: dict[str, np.ndarray] = {}
    for var in dv:
        lo, hi = stats[var]["min"], stats[var]["max"]
        if stats[var]["is_integer"]:
            axes[var] = np.arange(int(lo), int(hi) + 1, dtype=float)
        else:
            axes[var] = np.linspace(lo, hi, grid_points)

    fert_axis = axes[dv[0]]    # fertilizer_usage
    irrig_axis = axes[dv[1]]   # irrigation_frequency

    # Cartesian product → matrix of shape (n_irrig, n_fert)
    g_fert, g_irrig = np.meshgrid(fert_axis, irrig_axis)
    n_points = g_fert.size

    # Assemble feature matrix in the exact column order the model expects
    columns = []
    for col in feature_cols:
        if col == dv[0]:
            columns.append(g_fert.ravel())
        elif col == dv[1]:
            columns.append(g_irrig.ravel())
        else:
            columns.append(np.full(n_points, conditions[col]))

    X = np.column_stack(columns)
    preds_flat = booster.predict(X)
    preds_grid = preds_flat.reshape(g_fert.shape)

    best_idx = int(np.argmax(preds_flat))
    best_vals = {
        dv[0]: float(g_fert.ravel()[best_idx]),
        dv[1]: float(g_irrig.ravel()[best_idx]),
    }
    best_pred = float(preds_flat[best_idx])

    return best_vals, best_pred, preds_grid, fert_axis, irrig_axis


def print_results(best_vals: dict, best_pred: float, meta: dict) -> None:
    ts = meta["target_stats"]
    width = 50

    print("\n" + "=" * width)
    print(" RECOMMENDATION")
    print("=" * width)
    for k, v in best_vals.items():
        stat = meta["feature_stats"][k]
        if stat["is_integer"]:
            print(f"  {k:<32s}: {int(v)}")
        else:
            print(f"  {k:<32s}: {v:.2f}")
    print()
    print(f"  Predicted {meta['target']}")
    print(f"  {best_pred:.4f}  (dataset range {ts['min']:.4f} - {ts['max']:.4f})")
    print("=" * width)


# ── CLI parsing ───────────────────────────────────────────────────────────────

def parse_extra_flags(remainder: list[str]) -> dict:
    """Convert ['--label', 'rice', '--temperature', '23.5', …] → dict."""
    flags: dict[str, str] = {}
    i = 0
    while i < len(remainder):
        token = remainder[i]
        if token.startswith("--") and i + 1 < len(remainder):
            key = token[2:].replace("-", "_")
            flags[key] = remainder[i + 1]
            i += 2
        else:
            i += 1
    return flags


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Recommend fertilizer_usage and irrigation_frequency to "
            "maximise water_usage_efficiency for given field conditions."
        )
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Trained model file")
    parser.add_argument("--meta", default=DEFAULT_META, help="Model metadata JSON")
    parser.add_argument(
        "--conditions",
        metavar="JSON_FILE",
        help="JSON file with field conditions (skips interactive prompts)",
    )
    parser.add_argument(
        "--grid-points",
        type=int,
        default=FERTILIZER_GRID_POINTS,
        help=f"Grid resolution for continuous decision variable (default: {FERTILIZER_GRID_POINTS})",
    )
    # Anything not recognised above is treated as --field value pairs
    args, remainder = parser.parse_known_args()

    model_path = Path(args.model)
    meta_path = Path(args.meta)

    if not model_path.exists():
        print(f"Model file not found: {model_path}")
        print("Run train_model.py first.")
        return
    if not meta_path.exists():
        print(f"Metadata file not found: {meta_path}")
        print("Run train_model.py first.")
        return

    booster, meta = load_model_and_meta(model_path, meta_path)

    # ── collect field conditions ──────────────────────────────────────────────
    inline_flags = parse_extra_flags(remainder)

    if args.conditions:
        conditions = conditions_from_json(Path(args.conditions), meta)
        print(f"Conditions loaded from {args.conditions}.")
    elif inline_flags:
        conditions = conditions_from_flags(inline_flags, meta)
        unknown = set(inline_flags) - set(meta["feature_cols"])
        if unknown:
            print(f"Warning: unrecognised fields ignored: {sorted(unknown)}")
        used = set(inline_flags) - unknown - set(meta["decision_vars"])
        print(f"Using {len(used)} supplied condition(s); remaining fields set to dataset mean.")
    else:
        conditions = conditions_from_interactive(meta)

    # ── optimise ──────────────────────────────────────────────────────────────
    best_vals, best_pred, _, _, _ = optimise(
        booster, meta, conditions, grid_points=args.grid_points
    )

    print_results(best_vals, best_pred, meta)


if __name__ == "__main__":
    main()
