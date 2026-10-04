# -*- coding: utf-8 -*-
"""
flask_app.py
Flask demo for the Kickstarter Prediction mini-project.

Takes pre-launch campaign details, rebuilds the same features used in training
(engineered columns + MiniLM name embeddings), and shows the success probability
from each trained model (LightGBM, Random Forest, Logistic Regression, Ensemble).

Setup:  uv run modal volume get kickstarter-outputs models ./models
Run:    uv run python flask_app.py   ->  http://127.0.0.1:5000
"""

import json
import math
import os
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request
from sentence_transformers import SentenceTransformer

MODELS_DIR = os.environ.get("MODELS_DIR", "models")
DATA_FILE = os.environ.get("DATA_FILE", "ks_features_step2.csv")
EMB_MODEL = "all-MiniLM-L6-v2"
MODEL_FILES = {
    "Ensemble": "ensemble.pkl",
    "LightGBM": "lightgbm_model.pkl",
    "Random Forest": "random_forest.pkl",
    "Logistic Regression": "logistic_regression.pkl",
}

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
    """Load the scaler, encoders, feature order and every trained model saved by kickstarter_prediction.py."""
    def path(name):
        return os.path.join(MODELS_DIR, name)

    with open(path("feature_columns.json")) as f:
        feature_columns = json.load(f)
    models = {label: joblib.load(path(fname)) for label, fname in MODEL_FILES.items()
              if os.path.exists(path(fname))}
    return joblib.load(path("scaler.pkl")), joblib.load(path("encoders.pkl")), feature_columns, models


def load_lookups(encoders):
    """
    Build dropdown options plus two helpers from the training data:
      - category -> main_category (most common pairing)
      - currency -> approximate USD conversion rate (median of usd_goal_real / goal)
    """
    df = pd.read_csv(DATA_FILE, usecols=["category", "main_category", "currency", "goal", "usd_goal_real"])
    main_cat = df.groupby("category")["main_category"].agg(lambda s: s.mode().iloc[0]).to_dict()
    df = df[df["goal"] > 0]
    usd_rate = (df["usd_goal_real"] / df["goal"]).groupby(df["currency"]).median().round(4).to_dict()
    options = {col: sorted(enc.classes_.tolist()) for col, enc in encoders.items()}
    return options, main_cat, usd_rate


scaler, encoders, feature_columns, models = load_artifacts()
options, main_category_of, usd_rate = load_lookups(encoders)
embedder = SentenceTransformer(EMB_MODEL)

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

    X = pd.DataFrame([row])[feature_columns]
    return scaler.transform(X), main_category, usd_goal


def predict(form):
    X, main_category, usd_goal = build_features(form)
    probs = {label: float(model.predict_proba(X)[0, 1]) for label, model in models.items()}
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
    app.run(debug=False, port=int(os.environ.get("PORT", 5000)))
