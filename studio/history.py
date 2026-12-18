"""Prediction history stored as a local JSON file (newest first, capped)."""
import json
from datetime import datetime

from flask import current_app

CAP = 500


def _file():
    return current_app.config["DATA_DIR"] / "history.json"


def list_all():
    try:
        return json.loads(_file().read_text())
    except (FileNotFoundError, ValueError):
        return []


def add(model_id, model_name, inputs, summary):
    items = list_all()
    items.insert(0, {"time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "model_id": model_id,
                     "model_name": model_name, "inputs": inputs, "summary": summary})
    _file().write_text(json.dumps(items[:CAP]))


def clear():
    _file().write_text("[]")
