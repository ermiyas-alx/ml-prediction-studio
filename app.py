
from pathlib import Path

import joblib
import numpy as np
from flask import Flask, render_template, request, jsonify


app = Flask(__name__)

# Load the trained model once when the application starts
PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "saved_models" / "house_price_model.pkl"

house_price_model = joblib.load(MODEL_PATH)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return jsonify({"error": "Invalid request data."}), 400

    if data.get("model") != "linear":
        return jsonify({"error": "Unsupported model."}), 400

    try:
        house_size = float(data["house_size"])
        bedrooms = float(data["bedrooms"])
    except (KeyError, TypeError, ValueError):
        return jsonify({"error": "Please provide valid input values."}), 400

    if not np.isfinite(house_size) or not np.isfinite(bedrooms):
        return jsonify({"error": "Input values must be finite numbers."}), 400

    if house_size <= 0 or bedrooms < 0:
        return jsonify({"error": "Invalid house size or bedroom count."}), 400

    # Generate prediction
    prediction = house_price_model.predict(
        np.array([[house_size, bedrooms]])
    )[0]

    return jsonify({
        "message": "Prediction successful!",
        "predicted_price": float(prediction)
    })


if __name__ == "__main__":
    app.run(debug=True)
