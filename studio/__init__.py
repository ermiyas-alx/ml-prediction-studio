from flask import Flask, jsonify, render_template
from werkzeug.exceptions import HTTPException

from config import Config
from .utils import ApiError


def create_app(config_class=Config):
    app = Flask(__name__, template_folder="../templates", static_folder="../static")
    app.config.from_object(config_class)

    for key in ("DATASET_DIR", "MODEL_DIR", "DATA_DIR"):
        app.config[key].mkdir(parents=True, exist_ok=True)

    from .routes.datasets import bp as datasets_bp
    from .routes.training import bp as training_bp
    from .routes.models import bp as models_bp
    from .routes.predict import bp as predict_bp
    for bp in (datasets_bp, training_bp, models_bp, predict_bp):
        app.register_blueprint(bp)

    @app.get("/api/health")
    def health():
        return jsonify(status="ok")

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.errorhandler(ApiError)
    def handle_api_error(err):
        return jsonify(error=err.message), err.status

    @app.errorhandler(HTTPException)
    def handle_http_error(err):
        return jsonify(error=err.description), err.code

    @app.errorhandler(Exception)
    def handle_unexpected(err):
        app.logger.exception("Unhandled error")
        return jsonify(error="Internal server error."), 500

    return app
