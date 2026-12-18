from flask import Blueprint, jsonify, request

from .. import persistence
from ..utils import ApiError

bp = Blueprint("models", __name__, url_prefix="/api/models")


@bp.get("")
def list_all():
    return jsonify(models=persistence.list_models())


@bp.post("")
def save():
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        raise ApiError("Request body must be a JSON object.")
    meta = persistence.save_model(body.get("run_id"), body.get("name"))
    return jsonify(model={k: v for k, v in meta.items() if k != "results"}), 201


@bp.get("/<model_id>")
def get(model_id):
    return jsonify(persistence.get_meta(model_id))


@bp.delete("/<model_id>")
def delete(model_id):
    persistence.delete_model(model_id)
    return jsonify(deleted=model_id)
