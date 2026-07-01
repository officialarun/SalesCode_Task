"""Feature extraction for screen-recapture detection."""

import io

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.stats import kurtosis
from skimage.feature import canny
from skimage.filters import laplace
from skimage.transform import probabilistic_hough_line

from image_io import load_rgb

FFT_SCALES = (128, 256, 384)
EPS = 1e-8


def _rgb_to_hsv(rgb):
    """Vectorized RGB→HSV (faster than skimage for our use)."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    maxc = rgb.max(axis=-1)
    delta = maxc - rgb.min(axis=-1)
    v = maxc
    s = np.where(maxc <= EPS, 0.0, delta / (maxc + EPS))
    rc = (maxc - r) / (delta + EPS)
    gc = (maxc - g) / (delta + EPS)
    bc = (maxc - b) / (delta + EPS)
    h = np.select([maxc == r, maxc == g], [bc - gc, 2.0 + rc - bc], default=4.0 + gc - rc)
    h = (h / 6.0) % 1.0
    h = np.where(delta <= EPS, 0.0, h)
    return np.stack([h, s, v], axis=-1)


def _resize(img, max_side=256):
    w, h = img.size
    scale = max_side / max(w, h)
    if scale < 1.0:
        img = img.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.BILINEAR)
    return img


def _radial_profile(magnitude, n_bins=32):
    h, w = magnitude.shape
    cy, cx = h / 2.0, w / 2.0
    y, x = np.indices((h, w))
    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    bin_idx = np.clip(np.digitize(r, np.linspace(0, r.max(), n_bins + 1)) - 1, 0, n_bins - 1)
    return np.array([magnitude[bin_idx == i].mean() if np.any(bin_idx == i) else 0.0 for i in range(n_bins)])


def _fft_at_scale(gray, size):
    g = np.asarray(Image.fromarray((gray * 255).astype(np.uint8)).resize((size, size), Image.BILINEAR), dtype=np.float64) / 255.0
    g -= g.mean()
    spectrum = np.fft.fftshift(np.fft.fft2(g * np.outer(np.hanning(size), np.hanning(size))))
    profile = _radial_profile(np.log1p(np.abs(spectrum)))
    total = profile.sum() + EPS
    high = profile[int(32 * 0.6):]
    mid  = profile[int(32 * 0.3):int(32 * 0.6)]
    return {
        "fft_high_freq_ratio": float(high.sum() / total),
        "fft_high_band_peakiness": float(high.max() / (np.median(high) + EPS)),
        "fft_mid_band_peakiness": float(mid.max() / (np.median(mid) + EPS)) if len(mid) else 0.0,
    }


def fft_features(gray):
    feats = {}
    for size in FFT_SCALES:
        for k, v in _fft_at_scale(gray, size).items():
            feats[f"{k}_s{size}"] = v
    return feats


def banding_features(gray):
    out = {}
    for name, signal in [("row", gray.mean(axis=1)), ("col", gray.mean(axis=0))]:
        signal = signal - signal.mean()
        mag = np.abs(np.fft.rfft(signal * np.hanning(len(signal))))
        band = mag[5:] if len(mag) > 6 else mag
        out[f"{name}_banding_peakiness"] = float(band.max() / (np.median(band) + EPS))
    return out


def color_moment_features(rgb, hsv):
    feats = {}
    for name, ch in zip("rgb", np.moveaxis(rgb, -1, 0)):
        c = ch.ravel()
        std = c.std() + EPS
        feats[f"{name}_mean"] = float(c.mean())
        feats[f"{name}_std"] = float(std)
        feats[f"{name}_skew"] = float(np.mean(((c - c.mean()) / std) ** 3))
    for name, ch in zip(("h", "s", "v"), np.moveaxis(hsv, -1, 0)):
        c = ch.ravel()
        feats[f"{name}_mean"] = float(c.mean())
        feats[f"{name}_std"] = float(c.std())
    return feats


def color_diversity_features(rgb):
    q = (rgb * 15).astype(np.uint8)
    idx = (q[..., 0].astype(np.int32) << 8) | (q[..., 1].astype(np.int32) << 4) | q[..., 2]
    hist = np.bincount(idx.ravel(), minlength=4096).astype(np.float64)
    p = hist[hist > 0] / hist.sum()
    return {
        "color_entropy": float(-np.sum(p * np.log2(p))),
        "color_occupied_bins_frac": float((hist > 0).sum() / 4096),
    }


def glare_features(hsv):
    s, v = hsv[..., 1], hsv[..., 2]
    return {"glare_pixel_frac": float(((v > 0.92) & (s < 0.15)).mean())}


def blur_features(gray):
    return {"laplacian_var": float(laplace(gray).var())}


def texture_features(gray):
    residual = gray - gaussian_filter(gray, sigma=1.5)
    return {
        "noise_std": float(residual.std()),
        "noise_kurtosis": float(kurtosis(residual.ravel(), fisher=True)),
    }


def focus_uniformity_features(gray, grid=4):
    h, w = gray.shape
    ph, pw = h // grid, w // grid
    if ph < 8 or pw < 8:
        return {"focus_uniformity_cv": 0.0}
    variances = np.array([
        laplace(gray[i * ph:(i + 1) * ph, j * pw:(j + 1) * pw]).var()
        for i in range(grid) for j in range(grid)
    ])
    return {"focus_uniformity_cv": float(variances.std() / (variances.mean() + EPS))}


def border_features(gray):
    edges = canny(gray, sigma=2.0)
    min_len = max(8, int(min(gray.shape) * 0.3))
    lines = probabilistic_hough_line(edges, threshold=10, line_length=min_len, line_gap=3)
    n_h = n_v = 0
    for (x0, y0), (x1, y1) in lines:
        dx, dy = x1 - x0, y1 - y0
        if dx == 0 and dy == 0:
            continue
        angle = np.degrees(np.arctan2(dy, dx)) % 180
        if angle < 10 or angle > 170:
            n_h += 1
        elif 80 < angle < 100:
            n_v += 1
    return {"border_long_horizontal_lines": float(n_h), "border_long_vertical_lines": float(n_v)}


def ela_features(img, quality=90):
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    diff = np.abs(np.asarray(img, dtype=np.float64) - np.asarray(Image.open(buf).convert("RGB"), dtype=np.float64)).mean(axis=-1)
    return {"ela_mean": float(diff.mean()), "ela_std": float(diff.std()), "ela_high_frac": float((diff > 15).mean())}


_names = None


def extract_features(image):
    img = _resize(load_rgb(image))
    rgb = np.asarray(img, dtype=np.float64) / 255.0
    gray = rgb.mean(axis=2)
    hsv = _rgb_to_hsv(rgb)

    feats = {}
    feats.update(fft_features(gray))
    feats.update(banding_features(gray))
    feats.update(color_moment_features(rgb, hsv))
    feats.update(color_diversity_features(rgb))
    feats.update(glare_features(hsv))
    feats.update(blur_features(gray))
    feats.update(texture_features(gray))
    feats.update(focus_uniformity_features(gray))
    feats.update(border_features(gray))
    feats.update(ela_features(img))

    global _names
    if _names is None:
        _names = list(feats.keys())

    return np.array([feats[k] for k in _names], dtype=np.float64)


def feature_names():
    if _names is None:
        extract_features(Image.new("RGB", (64, 64), color=(128, 128, 128)))
    return list(_names)
