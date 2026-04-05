from pathlib import Path

MODEL_PATH = Path("lgbm_surrogate/model.lgb")
META_PATH = Path("lgbm_surrogate/model_meta.json")
GRID_POINTS = 60  # resolution for continuous decision-variable axis
TRAIN_SCRIPT = Path("train_model.py")
RETRAIN_TIMEOUT = 600  # seconds
