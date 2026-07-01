"""Real vs. photo-of-a-screen predictor.

Usage:
    python predict.py some_image.jpg
Prints ONE number from 0 to 1:
    0 = real photo,  1 = photo of a screen (recapture / fraud)
"""

import sys
from pathlib import Path

import joblib

import features
from image_io import load_rgb

MODELS_DIR = Path(__file__).parent / "models"
_model = None


def _load_model():
    global _model
    if _model is None:
        p = MODELS_DIR / "classical_model.joblib"
        if not p.exists():
            raise FileNotFoundError(f"Missing {p} — run `python train.py` first.")
        _model = joblib.load(p)
    return _model


def predict(image_path) -> float:
    img = load_rgb(image_path)
    vec = features.extract_features(img).reshape(1, -1)
    return float(_load_model().predict_proba(vec)[0, 1])


if __name__ == "__main__":
    print(f"{predict(sys.argv[1]):.6f}")
