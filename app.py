import html
import json
import mimetypes
import re
from pathlib import Path

import joblib
from flask import Flask, jsonify, render_template, request


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "sentiment_model.joblib"
VECTORIZER_PATH = BASE_DIR / "models" / "tfidf_vectorizer.joblib"
METRICS_PATH = BASE_DIR / "reports" / "metrics.json"

mimetypes.add_type("text/css", ".css", strict=True)
mimetypes.add_type("text/css", ".css", strict=False)
app = Flask(__name__)


def clean_text(text):
    text = html.unescape(str(text))
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[^a-zA-Z']", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.lower().strip()


def load_model():
    if not MODEL_PATH.exists() or not VECTORIZER_PATH.exists():
        return None, None
    return (
        joblib.load(MODEL_PATH),
        joblib.load(VECTORIZER_PATH),
    )


model, vectorizer = load_model()


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html", model_ready=model is not None)


@app.route("/api/metrics", methods=["GET"])
def metrics():
    if not METRICS_PATH.exists():
        return jsonify({"error": "Evaluation metrics are not available. Run python train_model.py first."}), 503

    with METRICS_PATH.open("r", encoding="utf-8") as file:
        return jsonify(json.load(file))


@app.route("/predict", methods=["POST"])
def predict():
    text = request.form.get("review", "").strip()
    if not text:
        return jsonify({"error": "Please enter a review."}), 400
    if model is None or vectorizer is None:
        return jsonify({"error": "Model not trained. Run python train_model.py first."}), 503

    features = vectorizer.transform([clean_text(text)])
    prediction = str(model.predict(features)[0])
    score = float(model.decision_function(features)[0])
    confidence = round(min(99.9, 50.0 + abs(score) * 25.0), 1)
    return jsonify(
        {
            "sentiment": prediction,
            "confidence": confidence,
        }
    )


if __name__ == "__main__":
    app.run(debug=True)
