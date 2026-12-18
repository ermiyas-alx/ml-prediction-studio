import pandas as pd
from flask import Blueprint, jsonify, request

from .. import history, inference
from ..utils import ApiError

bp = Blueprint("predict", __name__, url_prefix="/api")


@bp.post("/predict/<model_id>")
def predict(model_id):
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        raise ApiError("Request body must be a JSON object.")
    rows = body.get("rows")
    if not isinstance(rows, list) or not rows or not all(isinstance(r, dict) for r in rows):
        raise ApiError("'rows' must be a non-empty list of objects.")
    return jsonify(inference.run(model_id, pd.DataFrame(rows), body.get("threshold"), fill_missing=True))


@bp.post("/predict/<model_id>/csv")
def predict_csv(model_id):
    f = request.files.get("file")
    if f is None or not (f.filename or "").lower().endswith(".csv"):
        raise ApiError("Upload a .csv file (form field 'file').")
    try:
        df = pd.read_csv(f.stream)
    except Exception as exc:
        raise ApiError(f"Could not parse CSV: {exc}")
    return jsonify(inference.run(model_id, df, request.form.get("threshold"), fill_missing=False))


@bp.get("/history")
def get_history():
    return jsonify(history=history.list_all())


@bp.delete("/history")
def clear_history():
    history.clear()
    return jsonify(cleared=True)
