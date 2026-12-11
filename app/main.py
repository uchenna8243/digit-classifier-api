"""A small web API that serves the digit classifier."""
from flask import Flask, jsonify, request

from app.model import N_FEATURES, load

app = Flask(__name__)
model = load()


@app.get("/health")
def health():
    """Liveness check used by Docker and the CI pipeline."""
    return jsonify(status="ok")


@app.post("/predict")
def predict():
    """Predict the digit for one 8x8 image sent as 64 pixel values (0-16)."""
    data = request.get_json(silent=True) or {}
    pixels = data.get("pixels")
    if not isinstance(pixels, list) or len(pixels) != N_FEATURES:
        return jsonify(error=f"'pixels' must be a list of {N_FEATURES} numbers"), 400
    try:
        values = [float(p) for p in pixels]
    except (TypeError, ValueError):
        return jsonify(error="'pixels' must contain only numbers"), 400
    if any(v < 0 or v > 16 for v in values):
        return jsonify(error="pixel values must be between 0 and 16"), 400
    probabilities = model.predict_proba([values])[0]
    digit = int(probabilities.argmax())
    return jsonify(digit=digit, confidence=round(float(probabilities[digit]), 4))
