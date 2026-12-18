"""Dataset storage and profiling. Uploaded data is never modified."""
import json
import uuid
from datetime import datetime
from pathlib import Path

import pandas as pd
from flask import current_app

from .utils import ApiError, validate_id


def _dir() -> Path:
    return current_app.config["DATASET_DIR"]


def _csv_path(ds_id): return _dir() / f"{validate_id(ds_id)}.csv"
def _meta_path(ds_id): return _dir() / f"{validate_id(ds_id)}.json"


def save_upload(file_storage):
    name = file_storage.filename or ""
    if not name.lower().endswith(".csv"):
        raise ApiError("Only .csv files are supported.", 400)

    # Parse first, so invalid files are never stored.
    try:
        df = pd.read_csv(file_storage.stream)
    except Exception as exc:
        raise ApiError(f"Could not parse CSV: {exc}", 400)
    if df.empty or df.shape[1] < 2:
        raise ApiError("Dataset needs at least 2 columns and 1 row.", 400)
    if df.shape[1] > current_app.config["MAX_COLUMNS"]:
        raise ApiError("Too many columns (max 200).", 400)
    df.columns = [str(c).strip() for c in df.columns]
    if df.columns.duplicated().any():
        raise ApiError("Column names must be unique.", 400)

    ds_id = uuid.uuid4().hex[:12]
    df.to_csv(_csv_path(ds_id), index=False)
    meta = {
        "id": ds_id,
        "name": Path(name).name[:100],  # display only; never used as a path
        "uploaded_at": datetime.now().isoformat(timespec="seconds"),
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
    }
    _meta_path(ds_id).write_text(json.dumps(meta))
    return meta


def list_datasets():
    items = [json.loads(p.read_text()) for p in _dir().glob("*.json")]
    return sorted(items, key=lambda m: m["uploaded_at"], reverse=True)


def load_df(ds_id) -> pd.DataFrame:
    path = _csv_path(ds_id)
    if not path.exists():
        raise ApiError("Dataset not found.", 404)
    return pd.read_csv(path)


def get_meta(ds_id):
    path = _meta_path(ds_id)
    if not path.exists():
        raise ApiError("Dataset not found.", 404)
    return json.loads(path.read_text())


def delete_dataset(ds_id):
    get_meta(ds_id)
    _csv_path(ds_id).unlink(missing_ok=True)
    _meta_path(ds_id).unlink(missing_ok=True)


def _json_records(frame):
    # to_json maps NaN -> null and numpy types -> plain JSON types
    return json.loads(frame.to_json(orient="records"))


def profile(ds_id):
    df = load_df(ds_id)
    columns = [
        {
            "name": c,
            "dtype": str(df[c].dtype),
            "kind": "numeric" if pd.api.types.is_numeric_dtype(df[c]) else "categorical",
            "missing": int(df[c].isna().sum()),
            "unique": int(df[c].nunique(dropna=True)),
        }
        for c in df.columns
    ]
    desc = df.describe().T.reset_index().rename(columns={"index": "column"})
    return {
        "meta": get_meta(ds_id),
        "rows": int(len(df)),
        "n_columns": int(df.shape[1]),
        "duplicates": int(df.duplicated().sum()),
        "total_missing": int(df.isna().sum().sum()),
        "columns": columns,
        "statistics": _json_records(desc),
        "preview": _json_records(df.head(current_app.config["PREVIEW_ROWS"])),
    }


def unique_values(ds_id, column, limit=50):
    df = load_df(ds_id)
    if column not in df.columns:
        raise ApiError("Unknown column.", 404)
    counts = df[column].value_counts(dropna=False).head(limit)
    return [{"value": None if pd.isna(k) else str(k), "count": int(v)} for k, v in counts.items()]
