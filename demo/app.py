#Tiny live demo: webcam frame -> /predict -> real-vs-screen score.

#Run from the project root with `uv run demo/app.py`, then open
#http://localhost:5000 and grant camera access (localhost counts as a
#secure context, so no HTTPS setup is needed).


import base64
import io
import sys
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from predict import predict  # noqa: E402

app = Flask(__name__)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict_route():
    data = request.get_json(force=True)
    _header, encoded = data["image"].split(",", 1)
    img = Image.open(io.BytesIO(base64.b64decode(encoded)))
    score = predict(img)
    return jsonify({"score": score})


if __name__ == "__main__":
    app.run(debug=False, port=5000)
