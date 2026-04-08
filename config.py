import os
from pathlib import Path

MODEL_PATH = Path("lgbm_surrogate/model.lgb")
META_PATH = Path("lgbm_surrogate/model_meta.json")
GRID_POINTS = 60  # resolution for continuous decision-variable axis
TRAIN_SCRIPT = Path("train_model.py")
RETRAIN_TIMEOUT = 600  # seconds

# Retrain API auth
RETRAIN_API_TOKEN = os.getenv("RETRAIN_API_TOKEN", "")

# Azure Blob Storage
AZURE_ACCOUNT_NAME = os.getenv("AZURE_ACCOUNT_NAME", "")
AZURE_ACCOUNT_KEY = os.getenv("AZURE_ACCOUNT_KEY", "")
AZURE_CONTAINER_NAME = os.getenv("AZURE_CONTAINER_NAME", "")
AZURE_BLOB_NAME = os.getenv("AZURE_BLOB_NAME", "")
CSV_LOCAL_PATH = Path("data/Crop_recommendationV2.csv")
