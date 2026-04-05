from flask import Blueprint, jsonify, request

from model import build_conditions, load_model, optimise

bp = Blueprint("predict", __name__)


@bp.route("/predict", methods=["POST"])
def predict():
    """Optimise decision variables for the supplied field conditions."""
    try:
        booster, meta = load_model()
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 500

    body = request.get_json(silent=True)
    if body is None:
        body = {}
    if not isinstance(body, dict):
        return jsonify({"error": "Request body must be a JSON object."}), 400

    valid_input_keys = set(meta["feature_cols"]) - set(meta["decision_vars"])
    unknown = set(body.keys()) - valid_input_keys
    if unknown:
        return jsonify({
            "error": (
                f"Unknown or forbidden field(s): {sorted(unknown)}. "
                "See GET /schema for accepted fields."
            )
        }), 400

    try:
        conditions = build_conditions(body, meta)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    best_vals, best_pred = optimise(booster, meta, conditions)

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
        },
    })
