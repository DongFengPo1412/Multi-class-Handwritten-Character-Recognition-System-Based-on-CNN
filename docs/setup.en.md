# Handwritten Character Recognition and Correction — Setup and operation

[简体中文](setup.zh-CN.md) · **English** · [日本語](setup.ja.md) · [Overview](../README.md)

<a id="structure"></a>

## Structure and assets

```text
.
├── desktop_app.py
├── camera_detect.py
├── train.py / predict.py / ablation_benchmark.py
├── src/   # CNN, segmentation, correction, lexicon, cloud client, checks
├── checkpoints/ablation_benchmark_results.json
├── baiduocr/   # earlier standalone examples
├── requirements.txt
└── docs/       # trilingual guides and existing images
```

`data/`, `checkpoints/*.pth` and `baiduocr/key.txt` remain ignored. Follow the [checkpoint guide](checkpoint.en.md) to download and verify the historical Release asset; its manifest is tracked, its weights are not.

<a id="environment"></a>

## Environment and installation

Offline checks used Windows/Python 3.10.20, Torch 2.5.1+cu121, torchvision 0.20.1+cu121, OpenCV 4.11.0, NumPy 1.26.4. This is a check environment, not a lockfile or CUDA benchmark.

```powershell
python -m pip install -r requirements.txt
```

Tkinter/display and a camera are needed for the workbench. Training/prediction require EMNIST download space/network. Requirements are unpinned; check the PyTorch and torchvision versions and CUDA AMP support.

<a id="operation"></a>

## Workbench and optional cloud reference

Run `python desktop_app.py` from the repository root and confirm successful CNN loading in the console. Camera indices 0–3 are scanned, falling back to 0. Place text in the central square ROI; Space recognizes/resumes, Enter/Esc resumes, C switches cameras, B toggles cloud, Q quits. Before retrying, check the camera connection and press C to reopen the next listed device. With only one index, C retries it. Space on a focused button activates that button only.

Configure cloud credentials through `BAIDU_OCR_API_KEY`/`BAIDU_OCR_SECRET_KEY` or ignored `baiduocr/key.txt`; see [key.example.txt](../baiduocr/key.example.txt). With credentials, initialization requests a token, and enabled recognition uploads JPEG/Base64 ROI data to Baidu. Local processing works without credentials. Never commit keys.

Resuming, switching cameras, closing the app or disabling cloud OCR cancels pending uploads for that frame. Requests already sent cannot be recalled. Cloud errors omit URLs, credentials and response bodies.

`camera_detect.py` is a separate historical interface/processing path; its screenshots or timing do not establish every behavior of the primary entry. The legacy interface centers a square up to 350 pixels wide. During camera retries, `c` changes cameras and `q` exits. Disabling cloud OCR, switching cameras, quitting or recognizing a new frame cancels any unsent upload and discards late results. Starting a new recognition clears the previous segment overlay, including when no characters are detected.

<a id="training"></a>

## Training and historical experiments

```powershell
python train.py
python predict.py
python ablation_benchmark.py --samples 5000 --device cuda
```

The [CPU smoke tests](../tests/test_training_smoke.py) use synthetic batches to check training, checkpoint I/O and preservation of the previous weights on loss overflow. Training backs up the current weights before replacing them and generating plots. If the backup fails, training stops. The prediction script downloads data and opens plots. Preserve your own weights/results and read [evaluation limitations](technical-notes.en.md#evaluation). Repeating the same method does not remove its bias.

Run `python revert_model.py` only to restore a backup. Each save, backup or restore writes a temporary file in the destination directory, loads it strictly into the 62-class CNN and checks for finite values before atomic replacement. A damaged primary checkpoint stops training without replacing the backup. A missing backup or failed validation or replacement leaves the primary checkpoint intact and returns a nonzero exit code on restore.

Use a positive `--samples` value. If the selected glyphs cannot form every test string, the script lists the missing classes and saves only single-glyph scores. Only successful runs replace `checkpoints/ablation_benchmark_latest.json`. Missing, corrupt or incompatible weights return exit code 1. Check the exit code before reading the file. The archive stays intact.

<a id="checks"></a>

## Offline checks and troubleshooting

```powershell
python src/test_segmentation.py
python src/test_new_patterns.py
python -B -m unittest discover -s tests -v
```

The scripts cover 18 segmentation cases and 7 constructed probability cases. The final command runs 68 tests with synthetic data and local fixtures. These checks require no camera, released weights or cloud credentials. They do not estimate recognition accuracy.

| Symptom | Inspect |
| :--- | :--- |
| Initialization fails | Supply a compatible HandwrittenCNN checkpoint; missing/corrupt weights stop local initialization rather than producing random predictions. |
| Wrong text correction | Segmentation order, global height, format detection, out-of-lexicon names. |
| Threshold preview looks inverted | The desktop app displays the inverse of the white-on-black mask used for segmentation. Compare the same frozen ROI. |
| Slow result display | CNN/cloud in one worker, 80 ms polling, actual hardware; no fixed latency. |
| Fresh training fails | Torch/torchvision versions, scheduler API, downloads, Windows multiprocessing. |

The following command includes 12 [reliability tests](../tests/test_reliability.py) and 6 [downloader tests](../tests/test_checkpoint_download.py). In-memory responses exercise size and hash checks and the handling of existing weights without contacting GitHub.

```powershell
python -B -m unittest discover -s tests -v
```
