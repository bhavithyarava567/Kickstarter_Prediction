# -*- coding: utf-8 -*-
"""
flask_app.py
Flask demo for the Kickstarter Prediction mini-project.

Takes pre-launch campaign details, rebuilds the same features used in training
(engineered columns + MiniLM name embeddings), and shows the success probability
from each trained model (LightGBM, Random Forest, Logistic Regression, Ensemble).

Setup:  uv run modal volume get kickstarter-outputs models .
Run:    uv run python flask_app.py   ->  http://127.0.0.1:6060
"""

import json
import math
import os
from datetime import datetime

import joblib
import numpy as np
import onnxruntime as ort
from flask import Flask, jsonify, render_template, request
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

MODELS_DIR = os.environ.get("MODELS_DIR", "models")
LOOKUPS_FILE = os.environ.get("LOOKUPS_FILE", "inference_lookups.json")
EMB_MODEL_REPO = "sentence-transformers/all-MiniLM-L6-v2"
EMB_MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MODEL_FILES = {
    "Ensemble": "ensemble.pkl",
    "LightGBM": "lightgbm_model.pkl",
    "Random Forest": "random_forest.pkl",
    "Logistic Regression": "logistic_regression.pkl",
}


class NameEmbedder:
    def __init__(self):
        tokenizer_path = hf_hub_download(
            repo_id=EMB_MODEL_REPO,
            filename="tokenizer.json",
            revision=EMB_MODEL_REVISION,
        )
        model_path = hf_hub_download(
            repo_id=EMB_MODEL_REPO,
            filename="onnx/model.onnx",
            revision=EMB_MODEL_REVISION,
        )
        self.tokenizer = Tokenizer.from_file(tokenizer_path)
        self.tokenizer.no_padding()
        self.tokenizer.enable_truncation(max_length=256)

        options = ort.SessionOptions()
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            model_path,
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self.input_names = {item.name for item in self.session.get_inputs()}
        self.output_name = self.session.get_outputs()[0].name
        self.pad_token_id = self.tokenizer.token_to_id("[PAD]")
        if self.pad_token_id is None:
            raise ValueError("MiniLM tokenizer is missing its [PAD] token")

    def encode(self, texts):
        encodings = [self.tokenizer.encode(text) for text in texts]
        max_length = max(len(encoding.ids) for encoding in encodings)

        def padded(values, fill):
            return [value + [fill] * (max_length - len(value)) for value in values]

        inputs = {
            "input_ids": np.asarray(
                padded([encoding.ids for encoding in encodings], self.pad_token_id),
                dtype=np.int64,
            ),
            "attention_mask": np.asarray(
                padded([encoding.attention_mask for encoding in encodings], 0),
                dtype=np.int64,
            ),
        }
        if "token_type_ids" in self.input_names:
            inputs["token_type_ids"] = np.asarray(
                padded([encoding.type_ids for encoding in encodings], 0),
                dtype=np.int64,
            )

        hidden = self.session.run([self.output_name], inputs)[0]
        mask = inputs["attention_mask"].astype(np.float32)[..., None]
        pooled = (hidden * mask).sum(axis=1) / np.maximum(mask.sum(axis=1), 1e-9)
        return pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)


# Example campaigns to pre-fill the form during a demo
EXAMPLES = [
    {"label": "Indie board game", "name": "Dungeon Delvers: A Cooperative Card Game for 1-4 Players",
     "category": "Tabletop Games", "currency": "USD", "country": "US", "goal": 15000, "duration_days": 30},
    {"label": "Ambitious film", "name": "My Movie",
     "category": "Narrative Film", "currency": "USD", "country": "US", "goal": 250000, "duration_days": 60},
    {"label": "Small art book", "name": "Watercolour Birds of Britain - Illustrated Art Book",
     "category": "Art Books", "currency": "GBP", "country": "GB", "goal": 3000, "duration_days": 30},
]


def load_artifacts():
    """Load preprocessing artifacts and the standalone trained models."""
    def path(name):
        return os.path.join(MODELS_DIR, name)

    with open(path("feature_columns.json")) as f:
        feature_columns = json.load(f)
    models = {label: joblib.load(path(fname)) for label, fname in MODEL_FILES.items()
              if label != "Ensemble" and os.path.exists(path(fname))}
    return joblib.load(path("scaler.pkl")), joblib.load(path("encoders.pkl")), feature_columns, models


def load_lookups(encoders):
    """Load precomputed category and currency lookup tables."""
    with open(LOOKUPS_FILE) as f:
        lookups = json.load(f)
    options = {col: sorted(enc.classes_.tolist()) for col, enc in encoders.items()}
    return options, lookups["main_category_of"], lookups["usd_rate"]


scaler, encoders, feature_columns, models = load_artifacts()
options, main_category_of, usd_rate = load_lookups(encoders)
embedder = NameEmbedder()

app = Flask(__name__)


def build_features(form):
    """Recreate the training feature row for one campaign (same definitions as ks_features_step2.csv)."""
    name = form["name"].strip()
    category = form["category"]
    currency = form["currency"]
    goal = float(form["goal"])
    launch = datetime.fromisoformat(form["launch"])
    usd_goal = goal * usd_rate.get(currency, 1.0)
    main_category = main_category_of.get(category, "NA")

    row = {
        "category": category,
        "main_category": main_category,
        "currency": currency,
        "goal": goal,
        "country": form["country"],
        "usd_goal_real": usd_goal,
        "duration_days": int(form["duration_days"]),
        "goal_log": math.log1p(usd_goal),
        "name_len": len(name),
        "name_word_count": len(name.split()),
        "launch_year": launch.year,
        "launch_month": launch.month,
        "launch_weekday": launch.weekday(),
        "launch_hour": launch.hour,
    }
    for col, enc in encoders.items():
        row[col] = int(enc.transform([str(row[col])])[0])

    emb = embedder.encode([name])[0]
    row.update({f"name_emb_{i}": float(v) for i, v in enumerate(emb)})

    X = np.asarray([[row[col] for col in feature_columns]], dtype=np.float64)
    return scaler.transform(X), main_category, usd_goal


def predict(form):
    X, main_category, usd_goal = build_features(form)
    model_probs = {label: float(model.predict_proba(X)[0, 1]) for label, model in models.items()}
    probs = model_probs
    if all(label in model_probs for label in ("LightGBM", "Random Forest", "Logistic Regression")):
        probs = {
            "Ensemble": float(np.mean([
                model_probs["LightGBM"],
                model_probs["Random Forest"],
                model_probs["Logistic Regression"],
            ])),
            **model_probs,
        }
    headline = probs.get("Ensemble", next(iter(probs.values())))
    return {
        "success_probability": headline,
        "verdict": "Likely to succeed" if headline >= 0.5 else "Likely to fail",
        "models": probs,
        "main_category": main_category,
        "usd_goal": round(usd_goal, 2),
    }


@app.route("/", methods=["GET", "POST"])
def index():
    form = request.form if request.method == "POST" else None
    result, error = None, None
    if form:
        try:
            result = predict(form)
        except KeyError as e:
            error = f"Missing field: {e.args[0]}"
        except ValueError as e:
            error = f"Invalid input: {e}"
    return render_template("index.html", options=options, examples=EXAMPLES, form=form,
                           result=result, error=error, default_launch=datetime.now().strftime("%Y-%m-%dT%H:%M"))


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """JSON API: same fields as the form (name, category, currency, country, goal, duration_days, launch)."""
    try:
        return jsonify(predict(request.get_json(force=True)))
    except KeyError as e:
        return jsonify({"error": f"Missing field: {e.args[0]}"}), 400
    except ValueError as e:
        return jsonify({"error": f"Invalid input: {e}"}), 400


if __name__ == "__main__":
    app.run(debug=False, port=int(os.environ.get("PORT", 6060)))
