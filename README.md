# Handwritten Character Recognition and Correction

Camera-based alphanumeric OCR with character segmentation, geometric constraints, and lexicon decoding.

[简体中文](README_ZH.md) · **English** · [日本語](README_JA.md)

**Explore:** [Technical notes](docs/technical-notes.en.md) · [Setup and operation](docs/setup.en.md)

A PyTorch 62-class CNN is integrated with OpenCV preprocessing, line-band segmentation, normalized character crops, test-time augmentation, and a Tkinter workbench. The project explores the engineering gap between isolated-glyph classification and an inspectable text pipeline. Baidu handwriting OCR is an optional cloud reference, not training data for the local CNN.

## Processing pipeline

```mermaid
flowchart LR
    Camera[Camera ROI] --> Pre[Background and threshold processing]
    Pre --> Boxes[Line bands and character boxes]
    Boxes --> CNN[28x28 CNN and TTA]
    CNN --> Decode[Geometry and lexicon decoding]
    Decode --> UI[Tkinter results and diagnostics]
    Camera --> Cloud[Optional Baidu cloud OCR]
    Cloud --> UI
```

`desktop_app.py` is the primary entry. The GUI updates the camera preview; Space freezes an ROI for one background worker. Local processing precedes the optional cloud call, so the two results are not returned independently in parallel.

The desktop and camera examples use square crops. `LocalOCRRecognizer.recognize` also accepts rectangular images. Segmentation checks horizontal coordinates against the image width and vertical coordinates against its height.

## Features and engineering

| Module | Implementation |
| :--- | :--- |
| Image adaptation | Live preview and recognition share the same foreground mask. Border brightness selects background division, CLAHE and adaptive thresholding for light backgrounds, or filtering and Otsu thresholding for dark backgrounds. |
| Segmentation | Horizontal line projections, pixel-aligned contours, detached dots matched to stems, arch checks for wide glyphs, symmetric containment checks, height-aware filtering for narrow glyphs, iterative merging, split decisions based on projection valleys and stroke coverage on both sides, and reading-order heuristics. |
| Classification | Three convolution blocks, SiLU, BatchNorm, Dropout; 28×28 input and 62 classes; probabilities averaged across nine shifts and two rotations. |
| Checkpoints | Save, backup, restore and load operations check the CNN structure, finite tensor values and nonnegative batch normalization variances. Inference stops before decoding nonfinite scores. A NaN or infinite training or validation loss stops the run and preserves the last valid checkpoint. |
| Correction | Aspect ratio, global relative height, digit-to-letter confusions, same-length lexicon likelihoods, and format masks. |
| Workbench | Raw/corrected/cloud text, uncertain Top-3 candidates, threshold preview, numbered boxes, freeze/resume, and camera switching. Each new capture clears all three cards. Pending, cancelled and failed requests show their status instead of the previous text. |

See [source, architecture, and equations](docs/technical-notes.en.md). Lexicon decoding is not a generative language model; masks are neither complete identity validation nor Chinese plate recognition.

## Demonstration and evidence

![Historical desktop workbench](docs/images/demo_multiline_letters.png)

Stored screenshots cover digits, multiple lines, phone-like strings, and mixed sequences. Curves and confusion-matrix images are historical illustrations, not independent proof of current accuracy or speed.

Offline checks cover 18 segmentation cases, 7 correction examples and [68 unit tests](docs/setup.en.md#checks). One synthetic CPU batch exercised a training update, validation, checkpoint saving and reload. The cloud switch stays unavailable if initialization fails. Digit-only readings are preserved. For seven-character plate patterns, `AB12345` uses a two-letter prefix and `8B10850` keeps the initial placeholder. In short IDs such as `A0`, replacing zero with a letter requires both shape and classifier evidence when no word matches. For letter-heavy codes such as `STM32`, a word correction requires a lexicon match and support from the original character probabilities. For alphabetic words, a correction that changes a letter beyond case is rejected if the original character has probability ≥ 0.90 or the candidate has < 0.10 across both cases. Resuming the preview cancels pending uploads and discards late results. Recognition waits for the next valid frame.

In the legacy `camera_detect.py` interface, disabling cloud OCR, switching cameras, quitting or recognizing a new frame cancels unsent uploads and discards late results. Requests already sent cannot be recalled.

The [historical ablation](docs/technical-notes.en.md#evaluation) used synthetic sequences and geometry derived from ground truth. End-to-end camera accuracy remains unmeasured. Current runs report single glyphs separately from synthetic sequences. Each sequence stage reports both exact and case-insensitive matches. In the M1 single-glyph evaluation, each batch shares one random shift.

## Quick start

1. Use Python 3.10+ with Tkinter and install `requirements.txt`; select compatible Torch/torchvision builds for the actual device.
2. Obtain the compatible [historical checkpoint with hash verification](docs/checkpoint.en.md). GitHub Releases hosts the weights. The installer checks the staged copy’s size and hash before installing it without overwriting an existing file.
3. From the repository root:

```powershell
python desktop_app.py
```

Startup skips cameras that fail to open or deliver a valid frame. A failed camera read clears both previews and blocks recognition until a new frame arrives. Space starts recognition or resumes the preview. When a button has focus, Space activates only that button. Enter or Esc resumes the preview. C switches cameras, B toggles the cloud reference, and Q quits. See [setup, credentials, and training](docs/setup.en.md).

## Scope and next steps

The local vocabulary is `0–9/A–Z/a–z`, without Chinese, punctuation, or an end-to-end cursive sequence model. Segmentation, layout, and correction are heuristics that can split, merge, or rewrite text incorrectly.

The current training code uses disjoint 90/10 training and validation splits with seed 42, seeded workers and deterministic validation transforms. The released checkpoint predates these changes. Missing or incompatible weights stop initialization and trigger a desktop error dialog. `ablation_benchmark.py` exits with a nonzero status on invalid weights or nonfinite scores. It replaces the previous report only after writing and parsing the new JSON file. The historical curves do not measure the effect of these changes.

## Attribution and license

Maintained by **Chaoran Liu / 刘超然**. Source demonstrates CNN, vision, decoding, and GUI integration; individual/team ownership is not independently documented at module level, and established algorithms are not presented as wholly original research.

Application code uses the [MIT License](LICENSE). PyTorch, torchvision, OpenCV, EMNIST, and Baidu services retain their own terms. [Technical notes](docs/technical-notes.en.md) · [Setup](docs/setup.en.md)
