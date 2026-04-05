from flask import Blueprint, jsonify

from model import load_model

bp = Blueprint("schema", __name__)


@bp.route("/schema", methods=["GET"])
def schema():
    """Return accepted input field schema."""
    try:
        _, meta = load_model()
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 500

    decision_vars = set(meta["decision_vars"])
    cat_encoders = meta.get("cat_encoders", {})
    fields: dict = {}

    for col, stat in meta["feature_stats"].items():
        if col in decision_vars:
            continue
        if col in cat_encoders:
            fields[col] = {
                "type": "string",
                "valid_values": cat_encoders[col],
                "note": "Use exact string from valid_values list",
            }
        else:
            fields[col] = {
                "type": "integer" if stat["is_integer"] else "float",
                "min": stat["min"],
                "max": stat["max"],
                "default_mean": stat["mean"],
            }

    return jsonify({
        "context_fields": fields,
        "outputs_optimised_automatically": {
            col: {
                "type": "integer" if meta["feature_stats"][col]["is_integer"] else "float",
                "search_range": {
                    "min": meta["feature_stats"][col]["min"],
                    "max": meta["feature_stats"][col]["max"],
                },
            }
            for col in meta["decision_vars"]
        },
        "target": meta["target"],
        "target_range": meta["target_stats"],
    })
