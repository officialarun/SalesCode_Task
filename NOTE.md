# Spot the Fake Photo — Note

## Approach

I extract **38 classical, hand-crafted features** per image and train a
`HistGradientBoostingClassifier` (scikit-learn, no GPU).

Feature groups and why each matters:
- **Multi-scale moiré / FFT** (9 features): screen pixel grids alias against the camera
  sensor, producing periodic high-frequency energy. Computing at three resize scales
  (128 / 256 / 384 px) catches moiré regardless of how zoomed-in or far the recapture is.
- **Color & glare** (14 features): display panels clip to a narrower sRGB gamut, shifting
  colour moments and creating overexposed glare pixels from backlight or ambient reflection.
- **Noise residual** (2 features): camera sensor noise has a specific statistical signature;
  a re-quantised display image has different noise kurtosis and std even after denoising.
- **Row / column banding** (2 features): screen refresh lines and pixel-grid regularity
  leave periodic structure in row/column mean intensity signals.
- **Focus uniformity** (1 feature): a flat screen is at a constant focus distance, so
  sharpness should be spatially uniform. Real 3-D scenes vary with depth.
- **Border / bezel lines** (2 features): long straight edges from device bezels or
  photo-viewer chrome, detected via Canny edges + Hough transform.
- **Error Level Analysis** (3 features): re-saving the image at JPEG quality 90 and
  diffing pixel-for-pixel — a proxy for double-compression history. Turned out to be the
  single strongest individual feature (univariate AUC 0.69).

**Training data**: 5,050 real photos (50 collected + 5,000 COCO 2017 val) and 1,925
screen recaptures (112 self-collected + 1,813 from the RecaptureVision dataset). Each
source photo is augmented ×4 (brightness / contrast / crop / JPEG jitter), with all
augmented copies of the same source kept in the same CV fold to prevent leakage.

**What was measured and dropped**:
- *LBP texture histogram* — univariate AUC only 0.607, but produced −7.0 SHAP overfitting
  artifacts on keyboard-visible laptop recaptures. Removed.
- *CNN branch (EfficientNet-Lite0 fine-tuned)* — evaluated with COCO + online synthetic
  augmentation. Produced false positives on JPEG-compressed real photos (learned "heavy
  JPEG ≈ screen" because synthetic screens also use JPEG recompression). Classical model
  was more accurate and stable; CNN was dropped.

## Accuracy

**94.0%** honest cross-validated accuracy (group-aware 5-fold on 6,975 source photos,
27,900 augmented samples). **AUC 0.982**.

This is a reliable estimate: augmented copies of each source photo never cross fold
boundaries, so the number is not inflated by near-duplicates. The headline metric is
deliberately not the training-set score (which is ~100% and meaningless).

**Known gap**: clean recaptures of high-PPI / OLED screens with no visible moiré and no
UI chrome in frame are the hardest cases. Detecting these requires either chromatic-channel
moiré analysis or DCT double-compression analysis (see "What I'd improve" below).

## Latency

**~43 ms median (warm)** — models already loaded into memory, 40-call benchmark on a
13th Gen Intel Core i7-13650HX laptop CPU.

**~0.77 s cold** — fresh `python predict.py img.jpg` process including Python / sklearn /
scipy import overhead. One-time per process, not per image.

## Cost per image

- **On-device**: free. The model is a 380 KB joblib file; feature extraction is pure numpy
  / scipy / skimage with no ML framework. Trivially portable to Swift / Kotlin / C for
  direct phone deployment.
- **Cloud**: assuming a small CPU VM at ~$0.03/hr running this continuously at ~23 images/
  second (1 / 43 ms), compute cost ≈ **$0.001 per 1,000 images** (~**$1 per million**).
  Network / storage overhead would dominate at this point.

## What I'd Improve With More Time

1. **Chromatic moiré detection** — TV-scan-line rainbow moiré (colour banding) is invisible
   in grayscale because R, G, B values average out. Computing FFT and row/column periodicity
   on each colour channel separately, and detecting inter-channel phase offsets, would
   catch this class of recapture. One to two hours, no new dependencies.

2. **DCT double-compression analysis** — every recapture has been JPEG-compressed twice.
   The resulting periodic peaks in DCT coefficient histograms are scale-invariant and
   content-independent — the gold standard in JPEG forensics literature (Bianchi & Piva,
   Fridrich et al.). Requires raw DCT coefficient access (`jpegio` library), which was
   skipped here. ELA is a cheaper pixel-domain proxy.

3. **CNN once a properly labelled diverse dataset is available** — with enough real-world
   recaptures across screen types (OLED, matte, retina displays) and capture conditions, a
   fine-tuned EfficientNet-Lite0 should generalise better than classical features on
   high-PPI screens where moiré falls below the camera's Nyquist frequency.

## Advanced Questions

- **Keeping it accurate as cheaters adapt**: treat as an adversarial problem — continuously
  collect false negatives and retrain periodically; route borderline scores (0.3–0.7) to
  human review rather than forcing a binary decision.
- **Tiny + fast on a phone**: the 38 features (FFT, colour stats, ELA) port directly to
  native Swift / Kotlin with no ML framework; the gradient-boosted trees are a few-KB
  lookup structure. Sub-10 ms on a modern phone CPU is realistic.
- **Choosing the cutoff**: use the ROC curve on a held-out validation set and pick the
  threshold matching the asymmetric cost of fraud (missed detection) vs. false alarms
  (user friction). A "grey zone" (e.g. 0.3–0.7) routed to a re-take prompt avoids hard
  binary errors on borderline cases.
