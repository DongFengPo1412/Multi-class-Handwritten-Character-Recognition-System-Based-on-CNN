"""
Ablation Study Benchmark Script for Handwritten Character Recognition System
------------------------------------------------------------------------------
Compares shifted input, the dataset transform and 11-view TTA on single glyphs.
Synthetic sequences use label-derived geometry and a shared set of glyphs.
Report descriptive scores with explicit denominators and casing rules.

Author: DongFengPo1412 / Project Contributors
Usage: python ablation_benchmark.py [--samples 5000] [--device cuda/cpu]
"""

import os
import sys
import time
import random
import argparse
import json
import tempfile

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from src.checkpoint_io import checked_output, load_weights
from src.model import HandwrittenCNN
from src.utils import get_dataloaders, label_map
from src.corrector import HandwrittenCorrector

SEED = 42
STAGES = {
    "M1": "Randomly shifted input",
    "M2": "Dataset input, single pass",
    "M3": "11-view TTA",
    "M4": "TTA + label-derived geometry and word type",
    "M5": "TTA + label-derived geometry and decoder",
}


def score_sequences(pairs):
    """All stages use the same reference strings and the same case policies."""
    n = len(pairs)
    chars = sum(len(truth) for truth, _ in pairs)
    matched = sum(a == b for truth, pred in pairs for a, b in zip(truth, pred))
    exact = sum(truth == pred for truth, pred in pairs)
    folded = sum(truth.lower() == pred.lower() for truth, pred in pairs)
    return {
        "sequences": n, "characters": chars,
        "char_acc_exact": round(100 * matched / chars, 2),
        "seq_acc_exact": round(100 * exact / n, 2),
        "seq_acc_ignore_case": round(100 * folded / n, 2),
    }


def save_results(model_path, report):
    # The original JSON is cited by the historical notes and uses different metrics.
    path = os.path.join(os.path.dirname(model_path), "ablation_benchmark_latest.json")
    staged = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=os.path.dirname(path),
                                         encoding="utf-8", delete=False) as f:
            staged = f.name
            json.dump(report, f, indent=2, ensure_ascii=False, allow_nan=False)
        with open(staged, encoding="utf-8") as f:
            json.load(f)
        os.replace(staged, path)
        staged = None
    finally:
        if staged is not None:
            os.unlink(staged)
    print(f"Results saved to {path}")


def predict_tta_batch(model, img_batch, device):
    """
    TTA batch inference: 9 translations + 2 rotations (11 variants total)
    """
    b, c, h, w = img_batch.shape
    variants = []

    # 1. 9 Spatial shifts
    for dx in [-1, 0, 1]:
        for dy in [-1, 0, 1]:
            padded = F.pad(img_batch, (1, 1, 1, 1), mode='constant', value=0)
            shifted = padded[:, :, 1 + dy:1 + dy + 28, 1 + dx:1 + dx + 28]
            variants.append(shifted)

    # 2. 2 Rotations (+-5 degrees)
    for angle in [-5, 5]:
        rad = np.radians(angle)
        cos_a, sin_a = np.cos(rad), np.sin(rad)
        theta = torch.tensor([[cos_a, -sin_a, 0], [sin_a, cos_a, 0]],
                             dtype=torch.float32, device=device).unsqueeze(0).repeat(b, 1, 1)
        grid = F.affine_grid(theta, img_batch.size(), align_corners=False)
        rotated = F.grid_sample(img_batch, grid, align_corners=False, padding_mode='zeros')
        variants.append(rotated)

    # Combine: (11 * b, c, h, w)
    cat_tensor = torch.cat(variants, dim=0)
    with torch.no_grad():
        if device.type == 'cuda':
            with torch.amp.autocast('cuda'):
                logits = checked_output(model(cat_tensor))
                probs = F.softmax(logits, dim=1)
        else:
            logits = checked_output(model(cat_tensor))
            probs = F.softmax(logits, dim=1)

    # Reshape and mean across 11 variants: (11, b, num_classes) -> (b, num_classes)
    probs_reshaped = probs.view(11, b, -1)
    return probs_reshaped.mean(dim=0)


def shift_image_random(img_tensor, rng, max_shift=3):
    """
    Simulate unaligned physical handwriting crops with random spatial jitter
    """
    b, c, h, w = img_tensor.shape
    dx = rng.randint(-max_shift, max_shift)
    dy = rng.randint(-max_shift, max_shift)
    pad = max_shift + 1
    padded = F.pad(img_tensor, (pad, pad, pad, pad), mode='constant', value=0)
    return padded[:, :, pad + dy:pad + dy + 28, pad + dx:pad + dx + 28]


def run_ablation(test_samples=5000, device_str='cuda'):
    if test_samples <= 0:
        raise ValueError("--samples must be a positive integer")
    rng = random.Random(SEED)
    device = torch.device(device_str if torch.cuda.is_available() and device_str == 'cuda' else 'cpu')
    print("=" * 75)
    print(f"🚀 Handwritten Character Recognition Ablation Benchmark")
    print(f"   Device: {device} | Evaluation Test Samples: {test_samples} | Seed: {SEED}")
    print("=" * 75)

    # 1. Load Model
    model = HandwrittenCNN(num_classes=62).to(device)
    model_path = os.path.join(os.path.dirname(__file__), "checkpoints", "emnist_model.pth")
    if not os.path.exists(model_path):
        print(f"[-] Error: Checkpoint not found at {model_path}", file=sys.stderr)
        return

    try:
        load_weights(model, model_path)
        print(f"[+] Loaded weights successfully: {model_path}")
    except Exception as e:
        print(f"[-] Failed loading weights: {e}", file=sys.stderr)
        return
    model.eval()

    # 2. Load Test Dataset
    _, _, full_test_loader = get_dataloaders(batch_size=128)
    test_dataset = full_test_loader.dataset
    indices = list(range(min(test_samples, len(test_dataset))))
    if not indices:
        raise ValueError("The EMNIST test set is empty")
    sub_test_set = Subset(test_dataset, indices)
    eval_loader = DataLoader(sub_test_set, batch_size=256, shuffle=False, num_workers=0)

    # --- Phase 1: Character-Level Ablation ---
    print("\n[*] Phase 1: Evaluating Single Character Accuracy (M1 ~ M3)...")
    correct_m1 = 0  # Raw Unaligned Baseline (Simulating handwriting positioning variance)
    correct_m2 = 0
    correct_m3 = 0
    total_chars = 0

    t_start = time.time()
    with torch.no_grad():
        for batch_idx, (data, target) in enumerate(eval_loader):
            data, target = data.to(device), target.to(device)
            bsz = data.size(0)
            total_chars += bsz

            # M1: Unaligned baseline (simulate off-center pen stroke)
            data_unaligned = shift_image_random(data, rng, max_shift=2)
            out_m1 = checked_output(model(data_unaligned))
            pred_m1 = out_m1.argmax(dim=1)
            correct_m1 += (pred_m1 == target).sum().item()

            # M2: Standard dataset transform, no extra alignment
            out_m2 = checked_output(model(data))
            pred_m2 = out_m2.argmax(dim=1)
            correct_m2 += (pred_m2 == target).sum().item()

            # M3: TTA on the same dataset input
            probs_m3 = predict_tta_batch(model, data, device)
            pred_m3 = checked_output(probs_m3).argmax(dim=1)
            correct_m3 += (pred_m3 == target).sum().item()

            if (batch_idx + 1) % 10 == 0 or total_chars >= len(indices):
                print(f"    Evaluated {total_chars}/{len(indices)} characters ({time.time() - t_start:.1f}s)...")

    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "device": str(device),
        "seed": SEED,
        "stages": STAGES,
        "single_glyphs": {
            "samples": total_chars,
            "char_acc_exact": {
                stage: round(100 * correct / total_chars, 2)
                for stage, correct in zip(("M1", "M2", "M3"), (correct_m1, correct_m2, correct_m3))
            },
        },
        "synthetic_sequences": {"sequences": 0, "characters": 0},
    }
    for stage, score in report["single_glyphs"]["char_acc_exact"].items():
        print(f"    {stage} {STAGES[stage]}  {score:.2f}% ({total_chars} glyphs, case-sensitive)")

    print("\n[*] Phase 2: Synthetic sequences with label-derived geometry (M1 ~ M5)")

    # Collect class prototype images from test set for synthetic sequence generation
    class_images = {i: [] for i in range(62)}
    for data, target in eval_loader:
        for img, lbl in zip(data, target):
            c_idx = lbl.item()
            if len(class_images[c_idx]) < 20:
                class_images[c_idx].append(img)
        if all(len(class_images[i]) >= 15 for i in range(62)):
            break

    char_to_idx = {char: i for i, char in enumerate(label_map)}

    # Standard evaluation dictionary words & structured numbers
    test_word_list = [
        # English words prone to homoglyph confusions (l/1/i, o/0, s/5, etc.)
        "hello", "world", "system", "neural", "python", "zoom", "class", "vision", "model", "letter",
        "digit", "camera", "image", "matrix", "tensor", "kernel", "loss", "learn", "study", "code",
        "sample", "batch", "epoch", "label", "smooth", "weight", "input", "output", "layer", "stride",
        "device", "filter", "border", "detect", "robust", "signal", "vector", "mobile", "stream", "window",
        # Structured numbers & IDs
        "18339861180", "13800138000", "15912345678", "2026", "10850", "9124356780", "5201314",
        "31415926", "27182818", "88889999"
    ]

    missing = sorted({ch for word in test_word_list for ch in word if not class_images[char_to_idx[ch]]})
    if missing:
        print(f"Skipping synthetic sequences. Missing glyphs: {', '.join(missing)}. Increase --samples.")
        report["synthetic_sequences"]["missing_glyphs"] = missing
        save_results(model_path, report)
        return report

    corrector = HandwrittenCorrector()
    predictions = {stage: [] for stage in STAGES}
    for word in test_word_list:
        word_imgs = []
        word_imgs_unaligned = []
        aspect_ratios = []
        relative_heights = []

        is_numeric = word.isdigit()

        for ch in word:
            idx = char_to_idx[ch]
            # Pick a real sample from test set
            base_img = rng.choice(class_images[idx]).unsqueeze(0).to(device)
            word_imgs.append(base_img)
            word_imgs_unaligned.append(shift_image_random(base_img, rng, max_shift=2))

            # Geometric attributes
            if ch in "0Oo":
                aspect_ratios.append(0.48 if ch == '0' else 0.72)
            elif ch in "1lI":
                aspect_ratios.append(0.28)
            else:
                aspect_ratios.append(0.60)

            # Relative heights: lowercase symmetric vs uppercase
            if ch in "coszuvwx":
                relative_heights.append(0.68)
            elif ch.isupper() or ch.isdigit():
                relative_heights.append(1.0)
            else:
                relative_heights.append(0.95)

        # M1: Unaligned Raw argmax
        pred_m1_chars = []
        for img in word_imgs_unaligned:
            with torch.no_grad():
                pred_m1_chars.append(label_map[checked_output(model(img)).argmax(dim=1).item()])
        predictions["M1"].append((word, "".join(pred_m1_chars)))

        # M2: Dataset input, single pass
        pred_m2_chars = []
        for img in word_imgs:
            with torch.no_grad():
                pred_m2_chars.append(label_map[checked_output(model(img)).argmax(dim=1).item()])
        predictions["M2"].append((word, "".join(pred_m2_chars)))

        # M3: TTA probabilities
        tta_probs_list = []
        pred_m3_chars = []
        for img in word_imgs:
            probs = predict_tta_batch(model, img, device)
            tta_probs_list.append(probs.squeeze(0))
            pred_m3_chars.append(label_map[checked_output(probs).argmax(dim=1).item()])
        predictions["M3"].append((word, "".join(pred_m3_chars)))

        # M4: Geometry Adjusted (Aspect ratio + relative height without lexicon)
        ctx = "numeric" if is_numeric else "alpha"
        geo_probs = corrector.apply_geometry_corrections(tta_probs_list, aspect_ratios, relative_heights, ctx)
        pred_m4_chars = [label_map[checked_output(p).argmax().item()] for p in geo_probs]
        predictions["M4"].append((word, "".join(pred_m4_chars)))

        # M5: Keep the deployed correction rules, including numeric protection.
        _, decoded_str, _ = corrector.decode_sequence(tta_probs_list, aspect_ratios, relative_heights)
        predictions["M5"].append((word, decoded_str))

    synthetic = report["synthetic_sequences"]
    synthetic.update(sequences=len(test_word_list), characters=sum(map(len, test_word_list)), results={})
    print(f"{synthetic['sequences']} synthetic sequences, {synthetic['characters']} characters")
    print("Stage | Character (exact) | Sequence (exact) | Sequence (ignore case)")
    for stage, pairs in predictions.items():
        scores = score_sequences(pairs)
        print(f"{stage}    | {scores['char_acc_exact']:>15.2f}% | {scores['seq_acc_exact']:>14.2f}% "
              f"| {scores['seq_acc_ignore_case']:>20.2f}%  {STAGES[stage]}")
        for group, select in (("words", str.isalpha), ("digits", str.isdigit)):
            subset = [pair for pair in pairs if select(pair[0])]
            if subset:
                scores[group] = score_sequences(subset)
        synthetic["results"][stage] = scores

    save_results(model_path, report)
    return report


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Ablation Study Benchmark")
    parser.add_argument("--samples", type=int, default=5000, help="Number of test samples to evaluate")
    parser.add_argument("--device", type=str, default="cuda", help="Device to use: cuda or cpu")
    args = parser.parse_args()

    if args.samples <= 0:
        parser.error("--samples must be a positive integer")
    try:
        result = run_ablation(test_samples=args.samples, device_str=args.device)
    except FloatingPointError as exc:
        sys.exit(f"Benchmark stopped: {exc}")
    if result is None:
        sys.exit(1)
