
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    data = request.get_json()

    model = data.get("model")

    if model == "linear":

        house_size = data.get("house_size")
        bedrooms = data.get("bedrooms")

        print("House size:", house_size)
        print("Bedrooms:", bedrooms)

    return jsonify({
        "message": "Data received successfully!",
        "selected_model": model
    })


if __name__ == "__main__":
    app.run(debug=True)
