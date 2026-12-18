from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


class Config:
    DATASET_DIR = BASE_DIR / "datasets"
    MODEL_DIR = BASE_DIR / "saved_models"
    DATA_DIR = BASE_DIR / "data"          # history.json etc.
    MAX_CONTENT_LENGTH = 10 * 1024 * 1024  # 10 MB upload limit
    MAX_COLUMNS = 200
    PREVIEW_ROWS = 20
