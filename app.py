"""
Crop Recommendation Surrogate — Flask REST API
===============================================

Endpoints
---------
  GET  /         → API documentation
  GET  /schema   → Accepted input fields, types, ranges, valid categories
  POST /predict  → Optimal fertilizer_usage & irrigation_frequency for given conditions

Run
---
  python app.py                      # development (port 5000)
  flask --app app run --port 5000    # alternative
"""

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
from flask import Flask, jsonify, request

# ── configuration ─────────────────────────────────────────────────────────────

MODEL_PATH = Path("lgbm_surrogate/model.lgb")
META_PATH  = Path("lgbm_surrogate/model_meta.json")
GRID_POINTS = 60          # resolution for continuous decision-variable axis

# ── app & lazy model loader ───────────────────────────────────────────────────

app = Flask(__name__)

_booster: lgb.Booster | None = None
_meta: dict | None = None


def _load_model() -> tuple[lgb.Booster, dict]:
    global _booster, _meta
    if _booster is None:
        if not MODEL_PATH.exists():
            raise RuntimeError(f"Model file not found: {MODEL_PATH}. Run train_model.py first.")
        if not META_PATH.exists():
            raise RuntimeError(f"Metadata file not found: {META_PATH}. Run train_model.py first.")
        _booster = lgb.Booster(model_file=str(MODEL_PATH))
        with open(META_PATH, encoding="utf-8") as f:
            _meta = json.load(f)
    return _booster, _meta


# ── core helpers (ported from recommend.py) ───────────────────────────────────

def _encode_value(col: str, raw: str, meta: dict) -> float:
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


def _build_conditions(body: dict, meta: dict) -> dict[str, float]:
    """Build a numeric conditions dict; fill missing context fields with dataset mean."""
    decision_vars = set(meta["decision_vars"])
    conditions: dict[str, float] = {}
    for col in meta["feature_cols"]:
        if col in decision_vars:
            continue          # these are the outputs we optimise
        if col in body:
            conditions[col] = _encode_value(col, str(body[col]), meta)
        else:
            conditions[col] = meta["feature_stats"][col]["mean"]
    return conditions


def _optimise(
    booster: lgb.Booster,
    meta: dict,
    conditions: dict[str, float],
    grid_points: int = GRID_POINTS,
) -> tuple[dict, float]:
    """
    Grid-search over (fertilizer_usage × irrigation_frequency) and return
    the combination that maximises predicted water_usage_efficiency.
    """
    dv = meta["decision_vars"]         # [fertilizer_usage, irrigation_frequency]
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


# ── routes ────────────────────────────────────────────────────────────────────

@app.route("/", methods=["GET"])
def api_docs():
    """Return human-readable API documentation as JSON."""
    return jsonify({
        "name": "Crop Recommendation Surrogate API",
        "version": "1.0",
        "description": (
            "Given field conditions (soil, climate, crop type …), "
            "finds the fertilizer_usage and irrigation_frequency that "
            "maximise predicted water_usage_efficiency."
        ),
        "endpoints": {
            "GET /": {
                "description": "This documentation."
            },
            "GET /schema": {
                "description": (
                    "Returns the list of accepted input fields with their "
                    "type, min/max range, default value (dataset mean), and "
                    "valid categories for categorical fields."
                )
            },
            "POST /predict": {
                "description": (
                    "Optimise fertilizer_usage and irrigation_frequency "
                    "for the supplied field conditions."
                ),
                "request": {
                    "Content-Type": "application/json",
                    "body": (
                        "JSON object with any subset of context fields "
                        "(see GET /schema). Omitted fields default to the "
                        "dataset mean. Decision variables (fertilizer_usage, "
                        "irrigation_frequency) must NOT be included — they "
                        "are the outputs."
                    ),
                    "example": {
                        "label": "rice",
                        "temperature": 23.5,
                        "ph": 6.8,
                        "humidity": 82.0,
                        "rainfall": 210.0,
                        "N": 90,
                        "P": 40,
                        "K": 40
                    }
                },
                "responses": {
                    "200": {
                        "recommendation": {
                            "fertilizer_usage": "<float — optimal kg/ha>",
                            "irrigation_frequency": "<int — optimal times/week>"
                        },
                        "predicted_water_usage_efficiency": "<float>",
                        "target_range": {
                            "min": "<float>",
                            "max": "<float>"
                        },
                        "conditions_used": "<dict — all context fields used (supplied + defaulted)>"
                    },
                    "400": {"error": "<string — validation message>"},
                    "500": {"error": "<string — server error>"}
                }
            }
        }
    })


@app.route("/schema", methods=["GET"])
def schema():
    """Return accepted input field schema."""
    try:
        _, meta = _load_model()
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 500

    decision_vars = set(meta["decision_vars"])
    cat_encoders = meta.get("cat_encoders", {})
    fields: dict = {}

    for col, stat in meta["feature_stats"].items():
        if col in decision_vars:
            continue        # decision vars are outputs, not inputs
        if col in cat_encoders:
            fields[col] = {
                "type": "string",
                "valid_values": cat_encoders[col],
                "note": "Use exact string from valid_values list"
            }
        else:
            fields[col] = {
                "type": "integer" if stat["is_integer"] else "float",
                "min": stat["min"],
                "max": stat["max"],
                "default_mean": stat["mean"]
            }

    return jsonify({
        "context_fields": fields,
        "outputs_optimised_automatically": {
            col: {
                "type": "integer" if meta["feature_stats"][col]["is_integer"] else "float",
                "search_range": {
                    "min": meta["feature_stats"][col]["min"],
                    "max": meta["feature_stats"][col]["max"]
                }
            }
            for col in meta["decision_vars"]
        },
        "target": meta["target"],
        "target_range": meta["target_stats"]
    })


@app.route("/predict", methods=["POST"])
def predict():
    """Optimise decision variables for the supplied field conditions."""
    try:
        booster, meta = _load_model()
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 500

    body = request.get_json(silent=True)
    if body is None:
        body = {}
    if not isinstance(body, dict):
        return jsonify({"error": "Request body must be a JSON object."}), 400

    # Reject unknown keys (decision vars are also disallowed as inputs)
    valid_input_keys = set(meta["feature_cols"]) - set(meta["decision_vars"])
    unknown = set(body.keys()) - valid_input_keys
    if unknown:
        return jsonify({
            "error": f"Unknown or forbidden field(s): {sorted(unknown)}. "
                     f"See GET /schema for accepted fields."
        }), 400

    try:
        conditions = _build_conditions(body, meta)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    best_vals, best_pred = _optimise(booster, meta, conditions)

    # Present integer decision vars as ints
    recommendation = {
        k: int(v) if meta["feature_stats"][k]["is_integer"] else round(v, 4)
        for k, v in best_vals.items()
    }

    return jsonify({
        "recommendation": recommendation,
        "predicted_water_usage_efficiency": round(best_pred, 4),
        "target_range": meta["target_stats"],
        "conditions_used": {
            k: (int(v) if meta["feature_stats"][k]["is_integer"] else round(v, 4))
            for k, v in conditions.items()
        }
    })


# ── entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app.run(host="0.0.0.0", debug=True, port=5000)
