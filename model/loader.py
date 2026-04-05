import json

import lightgbm as lgb

from config import MODEL_PATH, META_PATH

_booster: lgb.Booster | None = None
_meta: dict | None = None


def load_model() -> tuple[lgb.Booster, dict]:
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


def reload_model() -> None:
    """Invalidate the in-memory cache so the next call to load_model() reads from disk."""
    global _booster, _meta
    _booster = None
    _meta = None
