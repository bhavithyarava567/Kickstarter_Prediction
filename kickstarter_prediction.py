# -*- coding: utf-8 -*-
"""
kickstarter_prediction.py
Verbose, well-documented script for the Kickstarter Prediction mini-project
(UE23CS352A – Machine Learning, Section C)
Authors: Bhavith Kumar Yarava (PES1UG23CS146), Ayush Mittal (PES1UG23CS126)

This script is a polished, end-to-end reproducible pipeline that:
 - Loads feature-engineered CSV (ks_features_step2.csv)
 - Encodes categorical features
 - Generates / loads SentenceTransformer embeddings for 'name' or 'blurb'
 - Scales features and applies SMOTE for balancing
 - Tunes LightGBM with Optuna
 - Trains LogisticRegression, RandomForest, LightGBM
 - Builds a soft-voting ensemble
 - Evaluates models (accuracy, precision, recall, f1, roc-auc)
 - Saves metrics and optionally saves trained models to disk

Notes:
 - This file is intentionally verbose and heavily commented for clarity and grading.
 - Run: python kickstarter_prediction.py --data ks_features_step2.csv --use_embeddings --save_models
 - Requirements: see README; key packages include scikit-learn, lightgbm, optuna, sentence-transformers,
   imbalanced-learn, pandas, numpy, joblib
"""

import os
import argparse
import logging
import json
from datetime import datetime

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             roc_auc_score, classification_report)
from sklearn.pipeline import Pipeline

from imblearn.over_sampling import SMOTE

from lightgbm import LGBMClassifier

import optuna
import joblib

# Optional: sentence-transformers for embeddings
try:
    from sentence_transformers import SentenceTransformer
    SENT_TRANSFORMERS_AVAILABLE = True
except Exception:
    SENT_TRANSFORMERS_AVAILABLE = False

# -------------------------
# Configuration & Logging
# -------------------------
DEFAULT_EMB_MODEL = "all-MiniLM-L6-v2"
EMBEDDING_FILENAME = "name_embeddings.npy"  # cached embeddings filename
MODEL_OUTPUT_DIR = "models"
METRICS_OUTPUT = "model_metrics.json"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("KickstarterPredict")

# -------------------------
# Utility Functions
# -------------------------
def ensure_dir(path):
    """Create directory if it doesn't exist."""
    if not os.path.exists(path):
        os.makedirs(path)
        logger.debug("Created directory: %s", path)

def load_data(csv_path):
    """
    Load the main CSV file.
    Expectation: file contains a 'target' column and may include a 'name' column.
    """
    logger.info("Loading dataset from: %s", csv_path)
    df = pd.read_csv(csv_path)
    logger.info("Loaded dataframe shape: %s", df.shape)
    return df

def encode_categoricals(df, categorical_cols):
    """
    Apply LabelEncoder for listed categorical columns.
    Returns a new DataFrame (copy) and dictionary of encoders for reproducibility.
    """
    df = df.copy()
    encoders = {}
    for col in categorical_cols:
        if col in df.columns:
            le = LabelEncoder()
            # Fill NA with string 'NA' to prevent errors
            df[col] = df[col].fillna("NA").astype(str)
            df[col] = le.fit_transform(df[col])
            encoders[col] = le
            logger.debug("Encoded column: %s (classes=%d)", col, len(le.classes_))
        else:
            logger.warning("Column %s not found in dataframe; skipping encoding.", col)
    return df, encoders

def generate_or_load_embeddings(df, text_col="name", model_name=DEFAULT_EMB_MODEL,
                                cache_path=EMBEDDING_FILENAME, batch_size=256, force_regen=False):
    """
    Generate sentence-transformer embeddings for a text column or load from cache if available.
    Returns a DataFrame with embedding columns ready to concatenate to features.
    """
    # If user requested regeneration but cache exists, remove it
    if os.path.exists(cache_path) and not force_regen:
        try:
            logger.info("Loading cached embeddings from %s", cache_path)
            emb = np.load(cache_path)
            logger.info("Loaded embeddings shape: %s", emb.shape)
            emb_df = pd.DataFrame(emb, columns=[f"{text_col}_emb_{i}" for i in range(emb.shape[1])])
            return emb_df
        except Exception as e:
            logger.warning("Failed to load cached embeddings: %s. Regenerating.", str(e))

    if not SENT_TRANSFORMERS_AVAILABLE:
        logger.error("sentence-transformers not available in this environment.")
        raise ImportError("Please install sentence-transformers to generate embeddings.")

    texts = df[text_col].fillna("").astype(str).tolist()
    logger.info("Generating embeddings for %d texts using model=%s (this may download the model on first run)...",
                len(texts), model_name)
    model = SentenceTransformer(model_name)
    emb = model.encode(texts, batch_size=batch_size, show_progress_bar=True)
    emb = np.asarray(emb)

    # Save to cache for speed in future runs
    np.save(cache_path, emb)
    logger.info("Saved embeddings to %s", cache_path)

    emb_df = pd.DataFrame(emb, columns=[f"{text_col}_emb_{i}" for i in range(emb.shape[1])])
    return emb_df

def prepare_features(df, target_col="target", text_col="name", categorical_cols=None,
                     use_text_embeddings=True, emb_cache=EMBEDDING_FILENAME, force_emb_regen=False):
    """
    Full feature preparation:
      - Encode categorical columns
      - Optionally create or load text embeddings and concatenate
      - Separate X and y
    Returns: X_df, y_series, encoders_dict
    """
    if categorical_cols is None:
        categorical_cols = ["category", "main_category", "currency", "country"]

    # Copy dataframe and drop columns known to be non-feature (commonly present)
    df = df.copy()
    drop_cols = [col for col in ["Unnamed: 0", "ID"] if col in df.columns]
    if drop_cols:
        logger.debug("Dropping columns: %s", drop_cols)
        df.drop(columns=drop_cols, inplace=True)

    if target_col not in df.columns:
        logger.error("Target column '%s' not found in DataFrame.", target_col)
        raise KeyError(f"Target column '{target_col}' not found.")

    # Encode categoricals
    df, encoders = encode_categoricals(df, categorical_cols)

    # Optionally create / load embeddings
    if use_text_embeddings and text_col in df.columns:
        emb_df = generate_or_load_embeddings(df, text_col=text_col, cache_path=emb_cache, force_regen=force_emb_regen)
        # Drop original text column and concatenate embeddings
        df = pd.concat([df.drop(columns=[text_col]), emb_df], axis=1)
        logger.info("Concatenated embeddings; new dataframe shape: %s", df.shape)
    else:
        if use_text_embeddings:
            logger.warning("Requested text embeddings but text column '%s' not present; skipping embeddings.", text_col)

    # Separate X and y
    y = df[target_col].astype(int)
    X = df.drop(columns=[target_col])
    logger.info("Prepared features X shape: %s, y shape: %s", X.shape, y.shape)
    return X, y, encoders

def balance_and_scale(X_train, y_train, X_test, scaler=None, smote=True):
    """
    Scale features and optionally apply SMOTE to training set.
    Returns: X_res_train, y_res_train, X_test_scaled, scaler_used
    """
    if scaler is None:
        scaler = StandardScaler()

    logger.info("Fitting scaler on training data...")
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    logger.debug("Scaled training shape: %s", X_train_scaled.shape)

    if smote:
        logger.info("Applying SMOTE to training data for balancing...")
        sm = SMOTE(random_state=42)
        X_res, y_res = sm.fit_resample(X_train_scaled, y_train)
        logger.info("After SMOTE, training set shape: %s", X_res.shape)
        return X_res, y_res, X_test_scaled, scaler
    else:
        logger.info("SMOTE disabled; returning scaled datasets without resampling.")
        return X_train_scaled, y_train, X_test_scaled, scaler

def evaluate_model(name, model, X_test, y_test):
    """
    Evaluate a trained model with standard metrics and return a dict of results.
    """
    preds = model.predict(X_test)
    probs = None
    try:
        probs = model.predict_proba(X_test)[:, 1]
    except Exception:
        # Some models may not implement predict_proba (e.g., certain SVMs)
        logger.debug("%s does not support predict_proba; ROC-AUC may be approximated.", name)

    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds)
    precision = precision_score(y_test, preds)
    recall = recall_score(y_test, preds)
    roc = roc_auc_score(y_test, probs) if probs is not None else None

    logger.info("=== %s Evaluation ===", name)
    logger.info("Accuracy: %.4f | F1: %.4f | Precision: %.4f | Recall: %.4f | ROC-AUC: %s",
                acc, f1, precision, recall, f"{roc:.4f}" if roc is not None else "N/A")
    logger.info("Classification Report:\n%s", classification_report(y_test, preds))
    return {
        "model": name,
        "accuracy": float(acc),
        "f1": float(f1),
        "precision": float(precision),
        "recall": float(recall),
        "roc_auc": float(roc) if roc is not None else None
    }

def optuna_tune_lgb(X, y, n_trials=10, device="cpu"):
    """
    Optuna objective function for LGBM hyperparameter tuning.
    On device="cuda" LightGBM trains on the GPU and CV folds run sequentially (one GPU).
    Returns best_params found.
    """
    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 300, 800),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 20, 128),
            "max_depth": trial.suggest_int("max_depth", 5, 12),
            "min_child_samples": trial.suggest_int("min_child_samples", 20, 200),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-6, 0.2, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-6, 0.2, log=True),
            "random_state": 42,
            "n_jobs": -1,
            "device_type": device,
        }
        model = LGBMClassifier(**params)
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        score = cross_val_score(model, X, y, cv=cv, scoring="roc_auc", n_jobs=1 if device == "cuda" else -1)
        return float(score.mean())

    study = optuna.create_study(direction="maximize")
    logger.info("Starting Optuna tuning for LightGBM (%d trials)...", n_trials)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    logger.info("Optuna best value: %.4f", study.best_value)
    logger.info("Optuna best params: %s", study.best_params)
    return study.best_params

def train_and_evaluate(X_res, y_res, X_test, y_test, save_models=True, optuna_trials=10, device="cpu"):
    """
    Train LR, RF and LightGBM (with optuna tuning), create an ensemble, evaluate and return metrics dict.
    """
    ensure_dir(MODEL_OUTPUT_DIR)
    metrics = []

    # -------------------------
    # LightGBM with Optuna tuning
    # -------------------------
    best_params = optuna_tune_lgb(X_res, y_res, n_trials=optuna_trials, device=device)
    lgb = LGBMClassifier(**best_params, device_type=device)
    logger.info("Training LightGBM with best params...")
    lgb.fit(X_res, y_res)
    metrics.append(evaluate_model("LightGBM", lgb, X_test, y_test))
    if save_models:
        joblib.dump(lgb, os.path.join(MODEL_OUTPUT_DIR, "lightgbm_model.pkl"))
        logger.info("Saved LightGBM model.")

    # -------------------------
    # Random Forest
    # -------------------------
    rf = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42, n_jobs=-1)
    logger.info("Training Random Forest...")
    rf.fit(X_res, y_res)
    metrics.append(evaluate_model("RandomForest", rf, X_test, y_test))
    if save_models:
        joblib.dump(rf, os.path.join(MODEL_OUTPUT_DIR, "random_forest.pkl"))
        logger.info("Saved Random Forest model.")

    # -------------------------
    # Logistic Regression
    # -------------------------
    lr = LogisticRegression(max_iter=1000, solver="lbfgs", class_weight="balanced", random_state=42)
    logger.info("Training Logistic Regression...")
    lr.fit(X_res, y_res)
    metrics.append(evaluate_model("LogisticRegression", lr, X_test, y_test))
    if save_models:
        joblib.dump(lr, os.path.join(MODEL_OUTPUT_DIR, "logistic_regression.pkl"))
        logger.info("Saved Logistic Regression model.")

    # -------------------------
    # Ensemble: Soft Voting
    # -------------------------
    ensemble = VotingClassifier(
        estimators=[("lgb", lgb), ("rf", rf), ("lr", lr)],
        voting="soft", n_jobs=1 if device == "cuda" else -1
    )
    logger.info("Training Voting Ensemble...")
    ensemble.fit(X_res, y_res)
    metrics.append(evaluate_model("Ensemble", ensemble, X_test, y_test))
    if save_models:
        joblib.dump(ensemble, os.path.join(MODEL_OUTPUT_DIR, "ensemble.pkl"))
        logger.info("Saved ensemble model.")

    # Persist metrics
    metrics_dict = {m["model"]: m for m in metrics}
    with open(METRICS_OUTPUT, "w") as f:
        json.dump(metrics_dict, f, indent=2)
    logger.info("Saved metrics to %s", METRICS_OUTPUT)

    return metrics_dict

def parse_args():
    p = argparse.ArgumentParser(description="Kickstarter Prediction - End-to-end script")
    p.add_argument("--data", type=str, default="ks_features_step2.csv", help="Path to feature CSV")
    p.add_argument("--text_col", type=str, default="name", help="Text column to embed (default: name)")
    p.add_argument("--target_col", type=str, default="target", help="Target column name (default: target)")
    p.add_argument("--use_embeddings", action="store_true", help="Generate and use text embeddings (requires sentence-transformers)")
    p.add_argument("--force_regen_emb", action="store_true", help="Force regeneration of embeddings even if cache exists")
    p.add_argument("--optuna_trials", type=int, default=10, help="Number of optuna trials for LightGBM")
    p.add_argument("--save_models", action="store_true", help="Save trained models to the models/ folder")
    p.add_argument("--no_smote", action="store_true", help="Disable SMOTE (useful for debugging)")
    p.add_argument("--random_state", type=int, default=42, help="Random seed")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu",
                   help="Train LightGBM on the GPU (needs a CUDA build of LightGBM)")
    return p.parse_args()

def main():
    args = parse_args()
    np.random.seed(args.random_state)

    logger.info("Starting Kickstarter Prediction pipeline")
    logger.info("Arguments: %s", vars(args))

    # 1. Load
    df = load_data(args.data)

    # 2. Prepare features
    categorical_cols = ["category", "main_category", "currency", "country"]
    X, y, encoders = prepare_features(
        df,
        target_col=args.target_col,
        text_col=args.text_col,
        categorical_cols=categorical_cols,
        use_text_embeddings=args.use_embeddings,
        emb_cache=EMBEDDING_FILENAME,
        force_emb_regen=args.force_regen_emb
    )

    # 3. Train/Test split
    logger.info("Performing train/test split (70/30 stratified)...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3,
                                                        stratify=y, random_state=args.random_state)
    logger.info("Train shape: %s | Test shape: %s", X_train.shape, X_test.shape)

    # 4. Scale + SMOTE
    X_res, y_res, X_test_scaled, scaler_used = balance_and_scale(X_train, y_train, X_test,
                                                                 scaler=None, smote=not args.no_smote)

    # Save preprocessing artifacts so the models can be used for inference (e.g. the Flask demo)
    if args.save_models:
        ensure_dir(MODEL_OUTPUT_DIR)
        joblib.dump(scaler_used, os.path.join(MODEL_OUTPUT_DIR, "scaler.pkl"))
        joblib.dump(encoders, os.path.join(MODEL_OUTPUT_DIR, "encoders.pkl"))
        with open(os.path.join(MODEL_OUTPUT_DIR, "feature_columns.json"), "w") as f:
            json.dump(list(X.columns), f)
        logger.info("Saved scaler, encoders and feature column order.")

    # 5. Train & evaluate
    metrics = train_and_evaluate(X_res, y_res, X_test_scaled, y_test,
                                 save_models=args.save_models, optuna_trials=args.optuna_trials,
                                 device=args.device)

    logger.info("Pipeline finished successfully. Metrics summary:\n%s", json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()

# EOF
