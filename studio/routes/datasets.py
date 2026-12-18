from flask import Blueprint, jsonify, request

from .. import datasets
from ..utils import ApiError

bp = Blueprint("datasets", __name__, url_prefix="/api/datasets")


@bp.get("")
def list_all():
    return jsonify(datasets=datasets.list_datasets())


@bp.post("")
def upload():
    file = request.files.get("file")
    if file is None or not file.filename:
        raise ApiError("No file provided (form field 'file').", 400)
    return jsonify(dataset=datasets.save_upload(file)), 201


@bp.get("/<ds_id>")
def inspect(ds_id):
    return jsonify(datasets.profile(ds_id))


@bp.get("/<ds_id>/unique/<column>")
def unique(ds_id, column):
    return jsonify(values=datasets.unique_values(ds_id, column))


@bp.delete("/<ds_id>")
def remove(ds_id):
    datasets.delete_dataset(ds_id)
    return jsonify(deleted=ds_id)
