<div align="center">

<h1>🔍 Spot the Fake Photo</h1>

<p>
Real camera photo → <code>0.0</code> &nbsp;·&nbsp; Photo of a screen / printout → <code>1.0</code><br>
<em>Take-home assignment for SalesCode AI &nbsp;·&nbsp; classical CV only &nbsp;·&nbsp; no GPU &nbsp;·&nbsp; no pretrained weights shipped</em>
</p>

<br>

<table>
<thead>
<tr>
<th>🎯&nbsp;Accuracy</th>
<th>📈&nbsp;AUC-ROC</th>
<th>⚡&nbsp;Warm&nbsp;Latency</th>
<th>💰&nbsp;Cost&nbsp;/&nbsp;1K&nbsp;images</th>
</tr>
</thead>
<tbody>
<tr>
<td align="center"><b>94.0%</b><br><sub>group-aware 5-fold CV</sub></td>
<td align="center"><b>0.982</b><br><sub>6,975 source photos · 27,900 samples</sub></td>
<td align="center"><b>~43 ms</b><br><sub>i7-13650HX CPU, warm</sub></td>
<td align="center"><b>~$0.001</b><br><sub>free on-device</sub></td>
</tr>
</tbody>
</table>

<br>

[📄&nbsp;Approach&nbsp;&amp;&nbsp;Method](NOTE.md#approach) &nbsp;·&nbsp;
[🔧&nbsp;What&nbsp;I'd&nbsp;Improve](NOTE.md#what-id-improve-with-more-time) &nbsp;·&nbsp;
[📋&nbsp;Full&nbsp;Technical&nbsp;Write-up](NOTE.md)

</div>

---

## Quick Start

```bash
uv sync                            # install dependencies (~100MB, no GPU needed)
python predict.py path/to/image.jpg   # score one image → prints 0.000–1.000
```

For testing a folder of images:

```bash
for img in ~/my_test_folder/*.jpg; do
    echo "$(python predict.py "$img")  $img"
done
```

To retrain from scratch after adding more images to `data/real/` or `data/screen/`:

```bash
python train.py
```

Live webcam demo (optional):

```bash
python demo/app.py        # open http://localhost:5000, allow camera access
```

---

## Architecture

38 hand-crafted features extracted per image → **HistGradientBoostingClassifier**
(scikit-learn, no GPU required).

**Feature groups:**

| Group | Features | What it detects |
|---|---|---|
| Multi-scale FFT / moiré | 9 | Screen pixel-grid aliasing at 128 / 256 / 384 px scales |
| Color & glare | 14 | Display gamut shift, overexposed glare pixels |
| Noise residual | 2 | Camera sensor noise signature vs. re-quantised display noise |
| Row / column banding | 2 | Screen refresh-line periodicity |
| Focus uniformity | 1 | Flat screen → uniform focus; real scene → depth-varying |
| Border / bezel lines | 2 | Straight edges from bezels or photo-viewer chrome |
| Error Level Analysis | 3 | Double-JPEG compression history from re-photographing |

A CNN (EfficientNet-Lite0) was trained and evaluated but measured to be both
less accurate and heavier on our dataset; the classical model outperformed it.

---

## Key Files

- [predict.py](predict.py) — required entry point: `python predict.py image.jpg` → score
- [train.py](train.py) — trains the model; reports honest cross-validated accuracy
- [features.py](features.py) — all 38 feature extraction functions
- [image_io.py](image_io.py) — image loading with HEIC (iPhone) support
- [demo/app.py](demo/app.py) — live webcam Flask demo
- [data/real/](data/real/) — real camera photos (training)
- [data/screen/](data/screen/) — screen-recapture photos (training) · source: [RecaptureVision](https://www.kaggle.com/datasets/aarush27/recapturevision?resource=download-directory&select=screen)
- **[NOTE.md](NOTE.md) — ⭐ full technical write-up (approach, accuracy, latency, cost, improvements)**

---

## Approach, Accuracy, and Honest Numbers
> Full detail in **[NOTE.md](NOTE.md)**

### Approach

Features are grounded in the physical process of photographing a screen. Every recapture
goes through two compression cycles, sits behind a flat pixel grid, and is focused at a
fixed distance — each leaving a detectable trace. Multi-scale FFT catches moiré regardless
of zoom level; ELA detects the double-JPEG compression history; focus uniformity fires when
the depth field is unnaturally constant (flat screen). No feature depends on image content,
making the detector content-agnostic.

A CNN was evaluated (EfficientNet-Lite0, fine-tuned on COCO + synthetic augmentation) but
produced false positives on JPEG-compressed real photos due to a simulation-to-real domain
gap. The classical model was more stable and accurate, so the CNN was dropped.

### Accuracy

**94.0% honest cross-validated accuracy** (group-aware 5-fold, so augmented copies of the
same source photo never cross fold boundaries — the number is not inflated by near-duplicates).

- Dataset: **6,975 source photos** — 5,050 real (50 collected + 5,000 COCO 2017 val) and
  1,925 screen recaptures (112 self-collected + 1,813 from the [RecaptureVision dataset](https://www.kaggle.com/datasets/aarush27/recapturevision?resource=download-directory&select=screen))
- Augmentation: each source photo → 4 variants (brightness/contrast/crop/JPEG jitter) = **27,900 training samples**
- AUC: **0.982**
- Known hard cases: clean, high-quality screen recaptures with no visible moiré and no UI
  chrome visible (kitchen, highway signs, etc.) — these require DCT double-compression
  analysis or a properly trained CNN to catch reliably.

### Latency

**~43 ms median (warm, models already loaded)** on a 13th Gen Intel Core i7-13650HX laptop CPU.
Cold process start (`python predict.py img.jpg` from scratch) takes ~0.77 s due to Python /
sklearn import overhead — that is a one-time cost per process, not per image.

### Cost per image

| Deployment | Cost |
|---|---|
| **On-device** | **Free** — pure numpy / sklearn, no ML framework; model is ~380 KB |
| Cloud CPU VM (~$0.02–0.05/hr) | **~$0.001 per 1,000 images** (~$1 per million) at ~23 images/sec |

---

## What I'd Improve With More Time

1. **Chromatic moiré detection** — current FFT/banding runs on grayscale; TV-scan-line
   rainbow moiré (chromatic, not luminance) cancels out in grayscale and is missed. Fix:
   compute periodicity on R, G, B channels separately and detect inter-channel phase offsets.

2. **DCT double-compression analysis** — the gold-standard forensic technique: periodic
   peaks in JPEG DCT coefficient histograms uniquely identify double-compressed images.
   Requires raw DCT access (`jpegio` library or custom JPEG parser); skipped here.

3. **Fine-tuned CNN with a properly labeled dataset** — once a larger real-world
   recapture dataset with diverse screen types (OLED, matte, retina) is available, a
   fine-tuned EfficientNet-Lite0 should generalise better than the classical features
   on high-PPI displays where moiré falls below the camera's Nyquist frequency.
