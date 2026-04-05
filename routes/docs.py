from flask import Blueprint, jsonify

bp = Blueprint("docs", __name__)


@bp.route("/", methods=["GET"])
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
                        "irrigation_frequency) must NOT be included — they are the outputs."
                    ),
                    "example": {
                        "label": "rice",
                        "temperature": 23.5,
                        "ph": 6.8,
                        "humidity": 82.0,
                        "rainfall": 210.0,
                        "N": 90,
                        "P": 40,
                        "K": 40,
                    },
                },
                "responses": {
                    "200": {
                        "recommendation": {
                            "fertilizer_usage": "<float — optimal kg/ha>",
                            "irrigation_frequency": "<int — optimal times/week>",
                        },
                        "predicted_water_usage_efficiency": "<float>",
                        "target_range": {"min": "<float>", "max": "<float>"},
                        "conditions_used": "<dict — all context fields used (supplied + defaulted)>",
                    },
                    "400": {"error": "<string — validation message>"},
                    "500": {"error": "<string — server error>"},
                },
            },
            "POST /retrain": {
                "description": (
                    "Retrain the surrogate model by running train_model.py. "
                    "The in-memory model is reloaded automatically once training completes."
                ),
                "request": {
                    "Content-Type": "application/json",
                    "body": "Optional JSON object with train_model.py CLI flags.",
                    "fields": {
                        "data": "Path to CSV data file (default: data/Crop_recommendationV2.csv)",
                        "n_estimators": "Number of boosting trees (default: 500)",
                        "cv_folds": "Cross-validation folds, 0 to skip (default: 5)",
                        "warm_start": "true to extend existing model instead of full retrain",
                    },
                    "example": {"n_estimators": 800, "warm_start": False},
                },
                "responses": {
                    "200": {
                        "status": "ok",
                        "message": "Model retrained and reloaded.",
                        "output": "<training log>",
                    },
                    "400": {"error": "<validation message>"},
                    "500": {"error": "<training failed message>", "output": "<stderr>"},
                },
            },
        },
    })
