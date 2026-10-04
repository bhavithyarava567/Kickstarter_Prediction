# -*- coding: utf-8 -*-
"""
modal_app.py
Runs the Kickstarter Prediction pipeline (kickstarter_prediction.py) on Modal GPUs.

 - embed: generates SentenceTransformer embeddings for project names on a T4 GPU
 - train: SMOTE + Optuna + LR/RF/LightGBM/Ensemble on an L4 GPU
     * LightGBM uses a CUDA build (device_type="cuda")
     * scikit-learn's LogisticRegression, RandomForest and SMOTE's NearestNeighbors run on
       the GPU through RAPIDS cuml.accel; the saved models are plain scikit-learn objects,
       so they load on any machine without a GPU.

Embeddings, trained models and metrics are stored in the "kickstarter-outputs" Modal Volume,
and model_metrics.json is also written to the local project folder.

Run:            uv run modal run modal_app.py
Fewer trials:   uv run modal run modal_app.py --optuna-trials 3
Get models:     uv run modal volume get kickstarter-outputs models .
"""

import json
import os
import sys

import modal

DATA_FILE = "ks_features_step2.csv"
REMOTE_DATA = f"/data/{DATA_FILE}"
OUTPUT_DIR = "/outputs"

# Pinned to match the local uv environment so the pickled models load in the Flask app.
# numpy/pandas/scikit-learn/joblib versions are the newest ones cuML 26.08 supports.
PINNED = [
    "pandas==3.0.3",
    "numpy==2.4.6",
    "scikit-learn==1.9.0",
    "imbalanced-learn==0.14.2",
    "optuna==5.0.0",
    "joblib==1.5.3",
]

app = modal.App("kickstarter-prediction")
volume = modal.Volume.from_name("kickstarter-outputs", create_if_missing=True)

embed_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(*PINNED, "lightgbm==4.7.0", "sentence-transformers==6.1.0")
    .add_local_file(DATA_FILE, REMOTE_DATA)
    .add_local_file("kickstarter_prediction.py", "/app/kickstarter_prediction.py")
)

train_image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.12")
    .apt_install("build-essential", "cmake")
    .uv_pip_install(*PINNED, "cuml-cu12==26.8.0", extra_index_url="https://pypi.nvidia.com")
    # LightGBM's PyPI wheel is CPU-only, so build it from source with CUDA support.
    # Modal's Python sets CC=clang, which this image doesn't have.
    .env({"CC": "gcc", "CXX": "g++"})
    .pip_install(
        "lightgbm==4.7.0",
        extra_options="--no-binary lightgbm --config-settings=cmake.define.USE_CUDA=ON",
    )
    .add_local_file(DATA_FILE, REMOTE_DATA)
    .add_local_file("kickstarter_prediction.py", "/app/kickstarter_prediction.py")
)


def load_pipeline():
    """Import the pipeline module from the container and run relative paths inside the volume."""
    sys.path.insert(0, "/app")
    os.chdir(OUTPUT_DIR)
    import kickstarter_prediction

    return kickstarter_prediction


@app.function(image=embed_image, gpu="T4", volumes={OUTPUT_DIR: volume}, timeout=30 * 60)
def embed(force_regen: bool = False):
    """Generate name embeddings on the GPU and cache them in the volume."""
    import torch

    ks = load_pipeline()
    print("CUDA available:", torch.cuda.is_available())
    df = ks.load_data(REMOTE_DATA)
    emb_df = ks.generate_or_load_embeddings(df, text_col="name", force_regen=force_regen)
    volume.commit()
    print("Embeddings shape:", emb_df.shape)


@app.function(image=train_image, gpu="L4", memory=32768, volumes={OUTPUT_DIR: volume}, timeout=2 * 60 * 60)
def train(optuna_trials: int = 10):
    """Run the full training pipeline on the GPU using the cached embeddings."""
    # Must run before scikit-learn is imported so its estimators are swapped for GPU versions
    import cuml.accel
    cuml.accel.install()

    volume.reload()
    ks = load_pipeline()
    sys.argv = [
        "kickstarter_prediction.py",
        "--data", REMOTE_DATA,
        "--use_embeddings",
        "--save_models",
        "--optuna_trials", str(optuna_trials),
        "--device", "cuda",
    ]
    ks.main()
    volume.commit()
    with open(ks.METRICS_OUTPUT) as f:
        return json.load(f)


@app.local_entrypoint()
def main(optuna_trials: int = 10, force_regen_emb: bool = False):
    embed.remote(force_regen=force_regen_emb)
    metrics = train.remote(optuna_trials=optuna_trials)
    with open("model_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))
    print("Saved model_metrics.json locally. Models are in the 'kickstarter-outputs' volume.")
