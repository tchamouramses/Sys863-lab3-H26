import subprocess
import sys

from flask import Blueprint, jsonify, request

from blob_storage import download_csv_from_blob
from config import RETRAIN_API_TOKEN, RETRAIN_TIMEOUT, TRAIN_SCRIPT
from model import reload_model

bp = Blueprint("retrain", __name__)


@bp.route("/retrain", methods=["POST"])
def retrain():
    """Retrain the model by running train_model.py with optional CLI flags."""
    auth = request.headers.get("Authorization", "")
    if not RETRAIN_API_TOKEN or auth != f"Bearer {RETRAIN_API_TOKEN}":
        return jsonify({"error": "Unauthorized."}), 401

    body = request.get_json(silent=True) or {}
    if not isinstance(body, dict):
        return jsonify({"error": "Request body must be a JSON object."}), 400

    if not TRAIN_SCRIPT.exists():
        return jsonify({"error": f"{TRAIN_SCRIPT} not found in the working directory."}), 500

    try:
        download_csv_from_blob()
    except Exception as exc:
        return jsonify({"error": f"Failed to download CSV from blob: {exc}"}), 500

    cmd = [sys.executable, str(TRAIN_SCRIPT)]

    allowed_str_flags = {"data", "model_out", "meta_out"}
    allowed_int_flags = {"n_estimators", "cv_folds"}

    for key in allowed_str_flags:
        if key in body:
            cmd += [f"--{key.replace('_', '-')}", str(body[key])]

    for key in allowed_int_flags:
        if key in body:
            try:
                cmd += [f"--{key.replace('_', '-')}", str(int(body[key]))]
            except (ValueError, TypeError):
                return jsonify({"error": f"Field '{key}' must be an integer."}), 400

    if body.get("warm_start"):
        cmd.append("--warm-start")

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=RETRAIN_TIMEOUT,
        )
    except subprocess.TimeoutExpired:
        return jsonify({"error": f"Training timed out after {RETRAIN_TIMEOUT} seconds."}), 500

    output = result.stdout + result.stderr

    if result.returncode != 0:
        return jsonify({"error": "Training failed.", "output": output}), 500

    reload_model()

    return jsonify({"status": "ok", "message": "Model retrained and reloaded.", "output": output})
