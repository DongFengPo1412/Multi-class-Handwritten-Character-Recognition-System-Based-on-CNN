# Handwritten Character Recognition and Correction — Technical notes

[简体中文](technical-notes.zh-CN.md) · **English** · [日本語](technical-notes.ja.md) · [Overview](../README.md)

<a id="source-map"></a>

## Modules and entry points

| Path | Responsibility |
| :--- | :--- |
| [desktop_app.py](../desktop_app.py) | Main workbench, camera, one worker, 80 ms result polling, frozen-frame boxes. |
| [src/camera_io.py](../src/camera_io.py) | Shared camera discovery, frame validation and device release for both interfaces. |
| [src/local_ocr.py](../src/local_ocr.py) | Preprocessing, segmentation, order, 11-view inference, word-level decoding. |
| [src/model.py](../src/model.py) / [src/utils.py](../src/utils.py) | CNN, labels, EMNIST orientation, augmentation, split. |
| [src/corrector.py](../src/corrector.py) / [lexicon](../src/words.txt) | 5459 unique accepted words, probability adjustment, length candidates, masks. |
| [train.py](../train.py) / [predict.py](../predict.py) | Training and separate evaluation demonstration; predict uses nine shifts, unlike the main 11-view path. |
| [ablation_benchmark.py](../ablation_benchmark.py) | Character/synthetic-sequence evaluation, subject to the limitations below. |
| [src/baidu_ocr.py](../src/baidu_ocr.py) | Credentials, HTTP token, JPEG/Base64 request, cloud response parsing. |

`camera_detect.py` is another OpenCV interface. It shares the updated segmentation entry but retains separate preprocessing/postprocessing; it is not identical to Tkinter. `baiduocr/` contains earlier standalone examples; the primary client is `src/baidu_ocr.py`.

<a id="preprocessing"></a>

## Images, characters, and layout

`recognize` uses mean border brightness 127 to select the background path. For dark ink with a uniform bright border, an inverse Otsu mask preserves thick strokes when the threshold is in [80, 175]. Other light backgrounds use an odd Gaussian kernel around 8% of the longer side, CLAHE (2.0, 8×8) and an adaptive window around 1.5% (minimum 3, constant 4). Dark backgrounds use median/Gaussian filtering and Otsu without division. The desktop preview and recognition both use `binarize_roi`. The preview inverts the mask for display. Only the legacy `camera_detect.py` uses a fixed 51×51 background kernel.

Both the line-band contour filter and the fallback for missing bands use the original image dimensions. Regression cases cover left and right glyphs in wide crops, separate lines in tall crops and square controls on light and dark backgrounds.

Segmentation estimates horizontal bands, then applies 2×2 closing/opening, contour filtering, and iterative merging within each band. Column projection valleys are checked in order of increasing ink density. A candidate span must be at least 18 pixels wide and at least 1.18 times the box height. Each side needs ink in at least 54% of the rows, and the valley must be deep enough relative to both peaks. If a slice is too small, the full box is retained. Pixel thresholds and square ROIs limit support for cursive and vertical layouts.

Complementary anchors align contours with the source image. Components that survive opening retain their fine endpoints. A dot can rejoin a narrow stem across bands. Three stems with two continuous upper arches stay together in a compact box.

Density controls dilation/erosion. Crops are resized to a longest side of 20, placed on 28×28, and translated by image moments:

```math
\Delta x=14-\frac{M_{10}}{M_{00}},\qquad \Delta y=14-\frac{M_{01}}{M_{00}}
```

Nearest-neighbor votes select the reading direction. The word gap threshold is `max(10, 0.55 × mean character size)` pixels. In horizontal text, if either adjacent glyph has an aspect ratio below 0.45, the threshold is at least 62% of the shorter glyph’s height. This keeps strings such as “111” together. Relative height uses the entire ROI, and horizontal lines are joined with spaces.

<a id="network"></a>

## CNN and training configuration

Three 3×3 convolution blocks use channels `1→32→64→128`, BatchNorm/SiLU, and two 2×2 pools with Dropout2d 0.15. Flatten 6272→512→62 includes fully connected Dropout 0.5. Convolution initialization is `kaiming_normal_(mode='fan_out', nonlinearity='relu')`, although activation is SiLU; the former input-channel-only initialization equation was inaccurate.

Main inference averages Softmax probabilities across nine one-pixel shifts and ±5° rotations:

```math
\bar p(c\mid x)=\frac1{11}\sum_{k=1}^{11}\mathrm{softmax}(f(T_kx))_c
```

Training/validation use disjoint 90/10 indices with seed 42 and separate dataset views; validation has no stochastic augmentation. Training and DataLoader workers are seeded. Historical curves were not regenerated, and these fixes do not establish an accuracy improvement.

Training specifies batch 128, Adam lr 0.001/weight_decay 1e-4, label smoothing 0.1, loss scheduler patience 3/factor 0.5, at most 25 epochs, accuracy-based early stopping after 7 stagnant epochs, and CUDA AMP. Configuration and GPU log strings do not prove the actual hardware, completed epochs, or results.

<a id="decoding"></a>

## Probability decoding and interaction

Aspect ratio 0.52, relative height 0.78, and context biases reweight and renormalize distributions. Uncertainty means Top-1 below 0.80 or a top-two gap below 0.20, exposing Top-3; this is not calibrated accuracy.

Lexicon search uses **equal-length** candidates and summed case probabilities. It has no explicit word-frequency prior or neural language model:

```math
W^*=\arg\max_{W\in D_N}\sum_{i=1}^{N}\ln\left(p_i(w_i^{lower})+p_i(w_i^{upper})+10^{-12}\right)
```

Scoring now iterates over `pruned_candidates`, not the full candidate list. No O(1) decoding, fixed latency, or lossless speedup is claimed.

Length/count rules select 18-character ID-like, 11-character phone-like, plate-like, alphabetic, or numeric masks. They do not validate checksums, real phone numbers, or Chinese province characters. A wrongly inferred format can overconstrain output. For seven characters with at least four digits, two leading ASCII letters select `license_plate_no_cn`. A leading digit followed by a city-code candidate retains the `license_plate` placeholder. All-digit strings take priority.

Digit-only strings bypass masks and geometry corrections. For all candidates, including alphabetic words from the lexicon, a change beyond letter case is rejected for the whole string if the original character scores ≥ 0.90 or the proposed character scores < 0.10 before masking (both cases combined for a proposed letter). Mixed strings classified as alphabetic must pass the same check and match a lexicon candidate. The same probability checks also apply to mixed strings classified as `neutral`. Without a lexicon match, the only digit–letter swap allowed in this case is `0` to `O/o`, which requires a width-to-height ratio of at least 0.77 and combined letter probability of at least 0.25. These are heuristic thresholds. The workbench logs changed positions.

GUI 30 ms is an additional callback delay, and results are polled every 80 ms; neither guarantees 30 FPS or 22.6 ms. One worker executes local then cloud processing, so the optional request delays joint display. Missing or incompatible weights abort initialization with an error, shown by the desktop entry as a dialog; inference never falls back to randomly initialized weights.

<a id="evaluation"></a>

## Historical results and limitations

Current output separates the EMNIST test prefix (M1–M3) from 50 synthetic sequences with 304 characters (M1–M5). M2 uses the standard dataset transform. All stages use the same strings and report case-sensitive character scores and both sequence matching rules. The JSON also separates 40 words and 10 digit strings. Geometry is derived from labels, so these scores do not measure camera accuracy or isolated module gains.

In the M1 single-glyph test, the script draws one horizontal and vertical offset pair per batch, each axis ranging from −2 to +2 pixels. With batches of 256, 5,000 glyphs use 20 draws. In the synthetic sequence test, M1 samples offsets per glyph.

The [archived JSON](../checkpoints/ablation_benchmark_results.json) records CUDA, 5000 glyphs, and 50 synthetic sequences on 2026-09-14:

| Stage | Recorded character % | Recorded sequence % |
| :--- | ---: | ---: |
| M1 | 84.24 | 16 |
| M2 | 84.98 | 12 |
| M3 | 84.90 | 14 |
| M4 | 86.51 | 46 |
| M5 | 87.17 | 90 |

These are not current camera metrics. M1 adds random shifts; M2 directly uses dataset inputs without calling centroid alignment. Sequences sample labeled test glyphs; aspect ratios/heights derive from true characters, and M4 receives true numeric/alphabetic context. M1–M3 and M4–M5 character scores use different populations; M5 sequence comparison ignores case. Cross-row differences do not isolate module contributions. Camera preprocessing and segmentation are absent.

[Training curves](images/training_curves.png), [confusion matrix](images/confusion_matrix.png), and [augmentation](images/data_augmentation_samples.png) remain historical illustrations. Raw epoch records, checkpoint binding, and full reproduction are missing, so 83% is not promoted to a current independently verified test accuracy.

| Historical UI | Historical UI |
| :---: | :---: |
| ![Digits](images/demo_digit_recognition.png) | ![Mixed](images/demo_mixed_alphanumeric.png) |
| ![Multiline](images/demo_multiline_letters.png) | ![Phone-like](images/demo_phone_number_rule.png) |

<a id="implementation-status"></a>

## Validation and further work

Eighteen segmentation cases, seven correction cases and 65 offline tests passed. In a separate CPU check with the released weights, OpenCV SIMPLEX samples of `HELLO` and `HELL0` each yielded five boxes (scale 2.2 or 2.4, thickness 5). Both produced raw `HELL0` and corrected `HELLO`. Check the raw reading when a code resembles a word. These synthetic samples do not measure handwriting accuracy.

Bounding boxes are sorted before merging. Containment is checked in both directions, and a narrow stroke near the line height can survive the relative area filter. On synthetic OpenCV SIMPLEX samples (scale 2.2, thickness 4), `INPUT`, `HIT` and `KIT` produced 5, 3 and 3 boxes. The historical model read the single vertical stroke as `1` in all three samples.

The former `demo2.py` is a multilingual API document, preserved as `baiduocr/baidu_api_examples.md`. Current Python sources pass static parsing.

2026-10-23 fixes: missing or incompatible checkpoints abort initialization, with a desktop error dialog, instead of random-model inference. Seven new reliability tests plus the existing three segmentation assertions and seven correction cases passed. No retraining, camera evaluation, or cloud request was performed. The historical checkpoint now has a versioned release, byte size and SHA-256; see [checkpoint notes](checkpoint.en.md). Independent real-photo evaluation and dataset versioning remain future work.
