from flask import Blueprint, jsonify, request

from .. import training

bp = Blueprint("training", __name__, url_prefix="/api")


@bp.post("/train")
def train():
    return jsonify(training.train(request.get_json(silent=True))), 201


@bp.get("/runs/<run_id>")
def run(run_id):
    r = training.get_run(run_id)
    return jsonify(run_id=run_id, config=r["config"], results=r["results"], created_at=r["created_at"])
