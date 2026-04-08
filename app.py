"""
Crop Recommendation Surrogate — Flask REST API
===============================================

Endpoints
---------
  GET  /         → API documentation
  GET  /schema   → Accepted input fields, types, ranges, valid categories
  POST /predict  → Optimal fertilizer_usage & irrigation_frequency for given conditions
  POST /retrain  → Retrain the model (runs train_model.py)

Run
---
  python app.py                      # development (port 5000)
  flask --app app run --port 5000    # alternative
"""

from flask import Flask

from blob_storage import download_csv_from_blob
from routes import docs_bp, predict_bp, retrain_bp, schema_bp


def create_app() -> Flask:
    download_csv_from_blob()

    app = Flask(__name__)
    app.register_blueprint(docs_bp)
    app.register_blueprint(schema_bp)
    app.register_blueprint(predict_bp)
    app.register_blueprint(retrain_bp)
    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="0.0.0.0", debug=True, port=5000)
