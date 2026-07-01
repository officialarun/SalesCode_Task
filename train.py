"""Train the screen-recapture detector and report cross-validated accuracy."""

import io
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from PIL import Image, ImageEnhance
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict

import features
from image_io import load_rgb

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
COCO_DIR = DATA_DIR / "coco_real" / "val2017"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".bmp", ".webp"}
N_SPLITS = 5
SEED = 42
N_AUG = 4


def _jpeg_round(img, quality):
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _crop_resize(img, frac):
    w, h = img.size
    cw, ch = max(1, int(w * frac)), max(1, int(h * frac))
    left, top = (w - cw) // 2, (h - ch) // 2
    return img.crop((left, top, left + cw, top + ch)).resize((w, h), Image.BILINEAR)


def augment(img, rng):
    bright = ImageEnhance.Brightness(img).enhance(float(rng.uniform(0.8, 1.2)))
    return [
        img,
        ImageEnhance.Contrast(bright).enhance(float(rng.uniform(0.85, 1.15))),
        _crop_resize(ImageEnhance.Color(img).enhance(float(rng.uniform(0.7, 1.3))), float(rng.uniform(0.9, 0.98))),
        _jpeg_round(img, int(rng.integers(45, 70))),
    ]


def list_images(folder):
    if not folder.exists():
        return []
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)


def build_dataset():
    real = list_images(DATA_DIR / "real") + list_images(COCO_DIR)
    screen = list_images(DATA_DIR / "screen")
    if len(real) < 10 or len(screen) < 10:
        print(f"Too few images: {len(real)} real, {len(screen)} screen.", file=sys.stderr)
        sys.exit(1)
    paths = real + screen
    y = np.array([0] * len(real) + [1] * len(screen))
    print(f"Dataset: {len(real)} real, {len(screen)} screen")
    return paths, y


def extract_features(paths, y):
    rng = np.random.default_rng(SEED)
    rows, labels, groups = [], [], []
    t0 = time.time()
    for i, p in enumerate(paths):
        try:
            img = load_rgb(p)
        except Exception as e:
            print(f"  skipping {p} ({e})", file=sys.stderr)
            continue
        for v in augment(img, rng)[:N_AUG]:
            rows.append(features.extract_features(v))
            labels.append(y[i])
            groups.append(i)
        if (i + 1) % 20 == 0 or i + 1 == len(paths):
            print(f"  {i + 1}/{len(paths)}")
    print(f"Extraction: {time.time() - t0:.1f}s, {len(labels)} samples")
    return np.array(rows), np.array(labels), np.array(groups)


def make_model():
    return HistGradientBoostingClassifier(random_state=SEED, class_weight="balanced")


def cross_validate(X, y, groups):
    sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    probs = cross_val_predict(make_model(), X, y, groups=groups, cv=sgkf, method="predict_proba")[:, 1]
    print(f"\n--- Results ---")
    print(f"accuracy={accuracy_score(y, probs > 0.5):.3f}  AUC={roc_auc_score(y, probs):.3f}")
    print(f"confusion matrix:\n{confusion_matrix(y, probs > 0.5)}")


def main():
    paths, y = build_dataset()
    X, y, groups = extract_features(paths, y)
    cross_validate(X, y, groups)

    model = make_model().fit(X, y)
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODELS_DIR / "classical_model.joblib")
    joblib.dump(features.feature_names(), MODELS_DIR / "feature_names.joblib")
    print(f"\nSaved to {MODELS_DIR}/")


if __name__ == "__main__":
    main()
