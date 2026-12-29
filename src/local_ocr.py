import cv2
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path

from src.checkpoint_io import checked_output, load_weights
from src.model import HandwrittenCNN
from src.utils import label_map
from src.corrector import HandwrittenCorrector

def preprocess_for_emnist(char_img):
    """
    针对 0.5mm 签字笔优化的 EMNIST 风格预处理
    """
    density = np.sum(char_img > 0) / float(char_img.size)
    kernel = np.ones((2, 2), np.uint8)

    if density < 0.25:
        char_img = cv2.dilate(char_img, kernel, iterations=1)
    elif density > 0.6:
        char_img = cv2.erode(char_img, kernel, iterations=1)

    h, w = char_img.shape
    if h > w:
        new_h, new_w = 20, max(int(20 * w / h), 1)
    else:
        new_h, new_w = max(int(20 * h / w), 1), 20

    char_resz = cv2.resize(char_img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    temp = np.zeros((28, 28), dtype=np.uint8)
    pad_h = (28 - new_h) // 2
    pad_w = (28 - new_w) // 2
    temp[pad_h:pad_h + new_h, pad_w:pad_w + new_w] = char_resz

    moments = cv2.moments(temp)
    if moments["m00"] != 0:
        cm_x = moments["m10"] / moments["m00"]
        cm_y = moments["m01"] / moments["m00"]
        shift_x = 14.0 - cm_x
        shift_y = 14.0 - cm_y
        M = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
        temp = cv2.warpAffine(temp, M, (28, 28))

    return temp


def predict_with_tta(model, img_tensor, device):
    """
    TTA 推理：通过 11 个变体的投票提升鲁棒性
    """
    batch = []
    for dx in [-1, 0, 1]:
        for dy in [-1, 0, 1]:
            padded = F.pad(img_tensor, (1, 1, 1, 1), mode='constant', value=0)
            shifted = padded[:, :, 1 + dy:1 + dy + 28, 1 + dx:1 + dx + 28]
            batch.append(shifted)

    for angle in [-5, 5]:
        rad = np.radians(angle)
        cos_a, sin_a = np.cos(rad), np.sin(rad)
        theta = torch.tensor([[cos_a, -sin_a, 0], [sin_a, cos_a, 0]],
                             dtype=torch.float32, device=device).unsqueeze(0)
        grid = F.affine_grid(theta, img_tensor.size(), align_corners=False)
        rotated = F.grid_sample(img_tensor, grid, align_corners=False, padding_mode='zeros')
        batch.append(rotated)

    batch_tensor = torch.cat(batch, dim=0)
    with torch.no_grad():
        if device.type == 'cuda':
            with torch.amp.autocast('cuda'):
                output = checked_output(model(batch_tensor))
                probs = F.softmax(output, dim=1)
        else:
            output = checked_output(model(batch_tensor))
            probs = F.softmax(output, dim=1)

    return probs.mean(dim=0, keepdim=True)


def box_center_x(box):
    return box[0] + box[2] / 2.0


def box_center_y(box):
    return box[1] + box[3] / 2.0


def group_boxes_by_reading_lines(boxes):
    if not boxes:
        return []

    # 1. 自适应排版检测（检测是否为竖排书写）
    is_vertical = False
    if len(boxes) >= 3:
        v_votes = 0
        h_votes = 0
        for i, b1 in enumerate(boxes):
            cx1 = b1[0] + b1[2] / 2.0
            cy1 = b1[1] + b1[3] / 2.0
            nn = None
            min_d = float('inf')
            for j, b2 in enumerate(boxes):
                if i == j:
                    continue
                cx2 = b2[0] + b2[2] / 2.0
                cy2 = b2[1] + b2[3] / 2.0
                d = (cx1 - cx2)**2 + (cy1 - cy2)**2
                if d < min_d:
                    min_d = d
                    nn = (cx2, cy2)
            if nn is not None:
                dx = abs(cx1 - nn[0])
                dy = abs(cy1 - nn[1])
                if dy > dx * 1.2:
                    v_votes += 1
                else:
                    h_votes += 1
        is_vertical = v_votes > h_votes

    # 2. 竖排排版逻辑 (Column-by-column)
    if is_vertical:
        widths = [w for _, _, w, _ in boxes]
        median_w = float(np.median(widths)) if widths else 1.0
        col_threshold = max(18.0, median_w * 0.65)
        columns = []

        for box in sorted(boxes, key=box_center_x):
            cx = box_center_x(box)
            target_col = None
            best_distance = None
            for col in columns:
                distance = abs(cx - col["center"])
                if distance <= col_threshold and (best_distance is None or distance < best_distance):
                    target_col = col
                    best_distance = distance

            if target_col is None:
                columns.append({"center": cx, "boxes": [box]})
            else:
                target_col["boxes"].append(box)
                target_col["center"] = float(np.mean([box_center_x(b) for b in target_col["boxes"]]))

        sorted_cols = sorted(columns, key=lambda item: item["center"])
        return [
            sorted(col["boxes"], key=lambda b: b[1])
            for col in sorted_cols
        ]

    # 3. 横排排版逻辑 (Row-by-row, 默认)
    if not boxes:
        return []

    heights = [h for _, _, _, h in boxes]
    median_h = float(np.median(heights)) if heights else 1.0
    line_threshold = max(18.0, median_h * 0.65)
    lines = []

    for box in sorted(boxes, key=box_center_y):
        cy = box_center_y(box)
        target_line = None
        best_distance = None
        for line in lines:
            distance = abs(cy - line["center"])
            if distance <= line_threshold and (best_distance is None or distance < best_distance):
                target_line = line
                best_distance = distance

        if target_line is None:
            lines.append({"center": cy, "boxes": [box]})
        else:
            target_line["boxes"].append(box)
            target_line["center"] = float(np.mean([box_center_y(b) for b in target_line["boxes"]]))

    return [
        sorted(line["boxes"], key=lambda b: b[0])
        for line in sorted(lines, key=lambda item: item["center"])
    ]


def sort_boxes_reading_order(boxes):
    ordered = []
    for line in group_boxes_by_reading_lines(boxes):
        ordered.extend(line)
    return ordered


def detect_is_vertical(boxes):
    if not boxes or len(boxes) < 3:
        return False
    v_votes = 0
    h_votes = 0
    for i, b1 in enumerate(boxes):
        cx1 = b1[0] + b1[2] / 2.0
        cy1 = b1[1] + b1[3] / 2.0
        nn = None
        min_d = float('inf')
        for j, b2 in enumerate(boxes):
            if i == j:
                continue
            cx2 = b2[0] + b2[2] / 2.0
            cy2 = b2[1] + b2[3] / 2.0
            d = (cx1 - cx2)**2 + (cy1 - cy2)**2
            if d < min_d:
                min_d = d
                nn = (cx2, cy2)
        if nn is not None:
            dx = abs(cx1 - nn[0])
            dy = abs(cy1 - nn[1])
            if dy > dx * 1.2:
                v_votes += 1
            else:
                h_votes += 1
    return v_votes > h_votes


def split_line_into_words(line_boxes, is_vertical):
    if not line_boxes:
        return []
    
    # Sort boxes: horizontal sorted by X, vertical sorted by Y
    if is_vertical:
        sorted_boxes = sorted(line_boxes, key=lambda b: b[1])
    else:
        sorted_boxes = sorted(line_boxes, key=lambda b: b[0])
        
    words = []
    current_word = [sorted_boxes[0]]
    
    for i in range(len(sorted_boxes) - 1):
        b1 = sorted_boxes[i]
        b2 = sorted_boxes[i+1]
        
        if is_vertical:
            # Vertical gap: b2's top - b1's bottom
            gap = b2[1] - (b1[1] + b1[3])
            char_size = (b1[3] + b2[3]) / 2.0
        else:
            # Horizontal gap: b2's left - b1's right
            gap = b2[0] - (b1[0] + b1[2])
            char_size = (b1[2] + b2[2]) / 2.0
            
        # Thin glyphs (e.g. 1) leave a wider gap even at a fixed pitch.
        space_threshold = max(10.0, 0.55 * char_size)
        if not is_vertical and min(b1[2] / b1[3], b2[2] / b2[3]) < 0.45:
            space_threshold = max(space_threshold, 0.62 * min(b1[3], b2[3]))

        if gap > space_threshold:
            words.append(current_word)
            current_word = [b2]
        else:
            current_word.append(b2)
            
    words.append(current_word)
    return words


def merge_close_runs(runs, max_gap):
    if not runs:
        return []

    merged = [runs[0]]
    for start, end in runs[1:]:
        last_start, last_end = merged[-1]
        if start - last_end - 1 <= max_gap:
            merged[-1] = (last_start, end)
        else:
            merged.append((start, end))
    return merged


def projection_runs(mask):
    runs = []
    start = None
    for idx, value in enumerate(mask):
        if value and start is None:
            start = idx
        elif not value and start is not None:
            runs.append((start, idx - 1))
            start = None
    if start is not None:
        runs.append((start, len(mask) - 1))
    return runs


def find_text_line_bands(binary_img):
    h, w = binary_img.shape
    if h == 0 or w == 0:
        return []

    row_projection = np.sum(binary_img > 0, axis=1).astype(np.float32)
    if row_projection.max() <= 0:
        return []

    kernel_size = max(3, min(15, int(h * 0.025) | 1))
    kernel = np.ones(kernel_size, dtype=np.float32) / float(kernel_size)
    smooth = np.convolve(row_projection, kernel, mode="same")
    active_threshold = max(2.0, min(w * 0.015, smooth.max() * 0.12))

    runs = projection_runs(smooth > active_threshold)
    runs = merge_close_runs(runs, max_gap=max(2, int(h * 0.01)))

    bands = []
    pad = max(2, int(h * 0.006))
    for start, end in runs:
        y1 = max(0, start - pad)
        y2 = min(h - 1, end + pad)
        band = binary_img[y1:y2 + 1, :]
        rows = np.where(np.sum(band > 0, axis=1) > 0)[0]
        cols = np.where(np.sum(band > 0, axis=0) > 0)[0]
        if len(rows) == 0 or len(cols) == 0:
            continue
        top = y1 + int(rows[0])
        bottom = y1 + int(rows[-1])
        if bottom - top + 1 >= 8 and len(cols) >= 4:
            bands.append((max(0, top - 1), min(h - 1, bottom + 1)))

    if not bands:
        return [(0, h - 1)]

    # Projection smoothing can isolate a dot in a separate band or suppress it.
    # Extend a band only when an actual stem beneath the dot supports the join.
    _, _, stats, _ = cv2.connectedComponentsWithStats(binary_img)
    dots = [(x, y, bw, bh) for x, y, bw, bh, area in stats[1:].tolist()
            if area >= 16 and 0.6 * bh <= bw <= 1.6 * bh and bh >= 4]
    if dots:
        for index, (top, bottom) in enumerate(bands):
            nearby = [d for d in dots if d[1] < top and top - d[1] <= 3 * d[3]]
            if not nearby:
                continue
            stems = contour_boxes_in_band(binary_img, top, bottom)
            for dot in nearby:
                if any(is_dot_above_stem(dot, stem) for stem in stems):
                    bands[index] = (min(bands[index][0], max(0, dot[1] - 1)), bottom)
        bands = merge_close_runs(bands, max_gap=0)
    return bands


def is_dot_above_stem(dot, stem):
    dx, dy, dw, dh = dot
    x, y, w, h = stem
    gap = y - dy - dh
    return (4 <= dh <= h * 0.56 and 0.6 * dh <= dw <= 1.6 * dh
            and 0 <= gap <= 1.8 * dh and w <= h * 0.45
            and x - 0.25 * w <= dx + dw / 2 <= x + 1.25 * w)


STROKE_KERNEL = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))


def close_strokes(binary):
    # Complementary anchors keep the even-sized kernel registered to the source.
    padded = cv2.copyMakeBorder(binary, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    expanded = cv2.dilate(padded, STROKE_KERNEL, anchor=(1, 1))
    return cv2.erode(expanded, STROKE_KERNEL, anchor=(0, 0))[1:-1, 1:-1]


def contour_boxes_in_band(binary_img, y1, y2, box_size=None):
    band = binary_img[y1:y2 + 1, :]
    if band.size == 0:
        return []
    img_h, img_w = binary_img.shape[:2]

    closed = close_strokes(band)
    # Opening identifies noise. Keep the full contour of each surviving stroke
    # so that fine endpoints still reach the classifier.
    cleaned = cv2.dilate(cv2.erode(closed, STROKE_KERNEL, anchor=(0, 0)),
                         STROKE_KERNEL, anchor=(1, 1))
    _, labels = cv2.connectedComponents(closed)
    keep = np.zeros(labels.max() + 1, dtype=np.uint8)
    keep[labels[cleaned > 0]] = 255
    keep[0] = 0
    contours, _ = cv2.findContours(keep[labels], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes = []
    for cnt in contours:
        x, local_y, w, h = cv2.boundingRect(cnt)
        area = cv2.contourArea(cnt)
        y = y1 + local_y
        margin_ok = 2 < x < img_w - 2 and 2 < y < img_h - 2
        if 15 < area < 30000 and margin_ok:
            boxes.append((x, y, w, h))
    return boxes


def split_wide_box(binary_img, box):
    x, y, w, h = box
    if w <= 0 or h <= 0:
        return []

    min_split_width = max(18, 1.18 * h)
    if w < min_split_width:
        return [box]

    target_char_w = max(9.0, h * 0.56)
    expected_count = int(round(w / target_char_w))
    if expected_count < 2:
        return [box]
    expected_count = min(expected_count, 12)

    crop = binary_img[y:y + h, x:x + w]
    if crop.size == 0:
        return [box]

    projection = np.sum(crop > 0, axis=0).astype(np.float32)
    if projection.max() <= 0:
        return [box]

    # A single wide glyph such as m can have three stems joined by two
    # full strokes. A thin bridge or whitespace between letters still splits.
    if w < 1.65 * h:
        stems = projection_runs(projection >= h * 0.7)
        if len(stems) == 3:
            gaps = [crop[:, end + 1:start] for (_, end), (start, _) in zip(stems, stems[1:])]
            if all(np.all(np.count_nonzero(gap[:h // 2], axis=0) >= max(2, 0.08 * h))
                   and gap.shape[1] >= 4 and not gap[h // 2:, 1:-1].any() for gap in gaps):
                return [box]

    kernel_size = max(3, min(9, int(w * 0.04) | 1))
    kernel = np.ones(kernel_size, dtype=np.float32) / float(kernel_size)
    smooth = np.convolve(projection, kernel, mode="same")

    low_threshold = max(1.0, smooth.max() * 0.16)
    low_cols = smooth <= low_threshold
    runs = []
    start = None
    for idx, is_low in enumerate(low_cols):
        if is_low and start is None:
            start = idx
        elif not is_low and start is not None:
            runs.append((start, idx - 1))
            start = None
    if start is not None:
        runs.append((start, w - 1))

    margin = max(4, int(w * 0.06))
    valley_centers = [
        (a + b) // 2
        for a, b in runs
        if b >= margin and a <= w - margin and (b - a + 1) <= max(10, int(w * 0.22))
    ]

    cuts = []
    min_gap = max(6, int(target_char_w * 0.45))
    for k in range(1, expected_count):
        ideal = int(round(k * w / expected_count))
        search_radius = max(7, int(target_char_w * 0.45))
        candidates = [c for c in valley_centers if abs(c - ideal) <= search_radius]
        if candidates:
            cut = min(candidates, key=lambda c: (smooth[c], abs(c - ideal)))
        else:
            left = max(margin, ideal - search_radius)
            right = min(w - margin, ideal + search_radius)
            if right <= left:
                cut = ideal
            else:
                local = smooth[left:right + 1]
                cut = left + int(np.argmin(local))

        if cuts and cut - cuts[-1] < min_gap:
            continue
        if cut < margin or w - cut < margin:
            continue
        cuts.append(cut)

    if not cuts:
        return [box]

    # A broad handwritten glyph is not necessarily a pair. Keep a cut only
    # if the neighboring strokes give it support on both sides.
    def supported(left, cut, right):
        if right - left < min_split_width:
            return False
        if min(cut - left, right - cut) < max(4, 0.14 * h):
            return False
        if min(np.count_nonzero(np.any(part, axis=1))
               for part in (crop[:, left:cut], crop[:, cut:right])) < 0.54 * h:
            return False
        peak = min(smooth[left:cut].max(), smooth[cut:right].max())
        # Keep a U-shaped glyph with a continuous base joining two stems.
        # Narrow connectors between neighbors still allow a cut.
        if w < 1.65 * h and peak >= 0.70 * h:
            base = crop[int(0.65 * h):, w // 4:w - w // 4]
            if (not crop[:h // 2, w // 4:w - w // 4].any()
                    and np.count_nonzero(base.all(axis=1)) >= max(3, 0.12 * h)):
                return False
        ratio = 0.85 if right - left >= 1.45 * h else 0.55
        return peak > 0 and smooth[cut] <= peak * ratio

    # Test the clearest boundaries first. Each accepted cut reduces the
    # remaining span, so a second cut has to justify itself in that span.
    # Include the central valley when the width also fits two glyphs.
    if expected_count == 3:
        lo, hi = int(0.38 * w), int(0.62 * w)
        center = lo + int(np.argmin(smooth[lo:hi]))
        if center not in cuts:
            cuts.append(center)
    boundaries = [0, w]
    for cut in sorted(cuts, key=lambda c: smooth[c]):
        index = next(i for i, x in enumerate(boundaries) if x > cut)
        if supported(boundaries[index - 1], cut, boundaries[index]):
            boundaries.insert(index, cut)
    if len(boundaries) == 2:
        return [box]

    parts = []
    for left, right in zip(boundaries, boundaries[1:]):
        part = crop[:, left:right]
        cols = np.where(np.sum(part > 0, axis=0) > 0)[0]
        rows = np.where(np.sum(part > 0, axis=1) > 0)[0]
        if len(cols) == 0 or len(rows) == 0:
            continue
        px = x + left + int(cols[0])
        py = y + int(rows[0])
        pw = int(cols[-1] - cols[0] + 1)
        ph = int(rows[-1] - rows[0] + 1)
        if pw >= 4 and ph >= 8 and (pw * ph) >= 45:
            parts.append((px, py, pw, ph))

    # Do not lose a stroke if one proposed slice is too small.
    if len(parts) != len(boundaries) - 1:
        return [box]
    return parts


def should_merge(box1, box2):
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2
    
    # Calculate overlap and gaps
    x1_max, x2_max = x1 + w1, x2 + w2
    y1_max, y2_max = y1 + h1, y2 + h2
    
    x_overlap = max(0, min(x1_max, x2_max) - max(x1, x2))
    y_overlap = max(0, min(y1_max, y2_max) - max(y1, y2))
    
    # Gaps (0 if they overlap)
    x_gap = max(0, max(x1, x2) - min(x1_max, x2_max))
    y_gap = max(0, max(y1, y2) - min(y1_max, y2_max))
    
    min_w = min(w1, w2)
    max_w = max(w1, w2)
    min_h = min(h1, h2)
    max_h = max(h1, h2)
    
    x_overlap_ratio = x_overlap / float(min_w) if min_w > 0 else 0
    y_overlap_ratio = y_overlap / float(min_h) if min_h > 0 else 0
    
    if is_dot_above_stem(box1, box2) or is_dot_above_stem(box2, box1):
        return True

    # 1. Nested/Containing relationship (one box is inside another)
    # Include some tolerance (3 pixels)
    is_nested = (x1 >= x2 - 3 and x1_max <= x2_max + 3 and y1 >= y2 - 3 and y1_max <= y2_max + 3) or \
                (x2 >= x1 - 3 and x2_max <= x1_max + 3 and y2 >= y1 - 3 and y2_max <= y1_max + 3)
    if is_nested:
        return True
        
    # 2. Vertical alignment (e.g., dot of 'i' or 'j', or vertical parts of broken letters)
    # High horizontal overlap (X overlap ratio > 0.4)
    if x_overlap_ratio > 0.4 or (x1 >= x2 - 2 and x1_max <= x2_max + 2) or (x2 >= x1 - 2 and x2_max <= x1_max + 2):
        combined_h = max(y1_max, y2_max) - min(y1, y2)
        # Check if they are vertically close
        # Combined height should not exceed 2.2 * max_h to avoid merging different text lines
        # Also, do not vertically merge two substantial boxes to avoid merging stacked letters/words
        is_both_substantial = (h1 >= 8 and h2 >= 8 and w1 >= 6 and w2 >= 6 and (w1 * h1) >= 50 and (w2 * h2) >= 50)
        if not is_both_substantial:
            if y_gap < max(15, min_h * 1.8) and combined_h <= max_h * 2.2:
                return True
            
    # 3. Horizontal splitting (broken stroke parts of the same letter side-by-side)
    # They should overlap vertically (same line)
    if y_overlap_ratio > 0.5:
        # If they actually overlap horizontally (x_overlap > 0), they must be part of the same letter
        if x_overlap > 0:
            return True
        # Keep separate tall characters, including I next to T.
        # A narrow gap alone does not identify a detached stroke.
        if x_gap >= 1 and min_h >= 0.70 * max_h and min_w >= 4:
            return False
        # If they are side-by-side:
        # - Extremely close: gap <= 3 pixels
        if x_gap <= 3:
            return True
        # A thin stem as tall as its neighbour can be a separate I or 1.
        if x_gap <= 6 and min_h < 0.75 * max_h and (min_w <= 5 or min_w * min_h < 120):
            return True
            
    # 4. Diagonal close proximity for tiny fragments
    if x_gap <= 2 and y_gap <= 2 and (min_w * min_h < 100 or max_w * max_h < 150):
        return True
        
    return False


def merge_bounding_boxes(raw_boxes, box_size, binary_img=None):
    if not raw_boxes:
        return []
        
    # Iterative merge algorithm
    current_boxes = sorted(raw_boxes)  # Make iterative grouping independent of contour order.
    while True:
        merged_any = False
        n = len(current_boxes)
        used = [False] * n
        next_boxes = []
        
        for i in range(n):
            if used[i]:
                continue
            box1 = current_boxes[i]
            for j in range(i + 1, n):
                if used[j]:
                    continue
                box2 = current_boxes[j]
                
                if should_merge(box1, box2):
                    # Merge them
                    x1, y1, w1, h1 = box1
                    x2, y2, w2, h2 = box2
                    new_x = min(x1, x2)
                    new_y = min(y1, y2)
                    new_w = max(x1 + w1, x2 + w2) - new_x
                    new_h = max(y1 + h1, y2 + h2) - new_y
                    box1 = (new_x, new_y, new_w, new_h)
                    used[j] = True
                    merged_any = True
            
            next_boxes.append(box1)
            used[i] = True
            
        current_boxes = next_boxes
        if not merged_any:
            break
            
    # Filter and sort
    # Use the line's full-size contours to keep specks out of the reference area.
    median_h = float(np.median([h for _, _, _, h in current_boxes]))
    areas = [w * h for _, _, w, h in current_boxes if h >= 0.75 * median_h]
    min_area_thresh = 0.15 * float(np.median(areas))

    valid_boxes = []
    for (x, y, w, h) in current_boxes:
        full_height_stem = w <= 0.25 * h and 0.75 * median_h <= h <= 1.25 * median_h
        if w >= 4 and h >= 5 and w * h >= 36 and (w * h >= min_area_thresh or full_height_stem):
            valid_boxes.append((x, y, w, h))

    if binary_img is not None:
        split_boxes = []
        for line in group_boxes_by_reading_lines(valid_boxes):
            for box in line:
                split_boxes.extend(split_wide_box(binary_img, box))
        valid_boxes = split_boxes

    return sort_boxes_reading_order(valid_boxes)


def segment_character_boxes(binary_img, raw_boxes, box_size=None):
    """Use image dimensions on each axis. Retain box_size for legacy square callers."""
    line_boxes = []
    for y1, y2 in find_text_line_bands(binary_img):
        raw_line_boxes = contour_boxes_in_band(binary_img, y1, y2, box_size)
        if raw_line_boxes:
            line_boxes.extend(merge_bounding_boxes(raw_line_boxes, box_size, binary_img=binary_img))

    if line_boxes:
        return sort_boxes_reading_order(line_boxes)

    return merge_bounding_boxes(raw_boxes, box_size, binary_img=binary_img)



def binarize_roi(roi: np.ndarray) -> np.ndarray:
    """Return white strokes on black for both live preview and recognition."""
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    if np.mean(border) < 127:
        # On a dark board, background division would amplify the background.
        blur = cv2.GaussianBlur(cv2.medianBlur(gray, 3), (3, 3), 0)
        return cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]

    # For high-contrast ink on a uniform light background, a small
    # adaptive window can hollow out strokes wider than the window.
    if np.min(border) >= 200 and np.ptp(border) <= 25 and np.min(gray) < 80:
        blur = cv2.GaussianBlur(cv2.medianBlur(gray, 3), (3, 3), 0)
        level, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        if 80 <= level <= 175:
            return mask

    # Scale the illumination estimate and threshold window with the ROI.
    side = max(gray.shape)
    kernel = int(side * 0.08) | 1
    bg = cv2.GaussianBlur(gray, (kernel, kernel), 0)
    gray_no_shadow = cv2.divide(gray, bg, scale=255)
    enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray_no_shadow)
    blur = cv2.GaussianBlur(cv2.medianBlur(enhanced, 3), (3, 3), 0)
    block_size = max(3, int(side * 0.015) | 1)
    thresh = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, block_size, 4)
    border = np.concatenate([thresh[0, :], thresh[-1, :], thresh[:, 0], thresh[:, -1]])
    return 255 - thresh if np.mean(border) > 127 else thresh


class LocalOCRResult:
    def __init__(self, raw_text: str, character_count: int, line_count: int, corrected_text: str, contexts: list[str], threshold: np.ndarray, uncertain: list[str], boxes: list = None):
        self.raw_text = raw_text
        self.character_count = character_count
        self.line_count = line_count
        self.corrected_text = corrected_text
        self.contexts = contexts
        self.threshold = threshold
        self.uncertain = uncertain
        self.boxes = boxes or []


class LocalOCRRecognizer:
    def __init__(self, weights_path=None, *, device=None, warmup=True):
        project_root = Path(__file__).resolve().parent.parent
        weights_path = Path(weights_path) if weights_path is not None else project_root / "checkpoints/emnist_model.pth"
        if not weights_path.is_file():
            raise FileNotFoundError(f"CNN checkpoint is required: {weights_path}. No random-model fallback is used.")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = HandwrittenCNN(num_classes=62).to(self.device)
        try:
            load_weights(self.model, weights_path)
            print(f"[+] LocalOCRRecognizer: Loaded CNN weights from {weights_path}.")
        except Exception as e:
            raise RuntimeError(f"Cannot load compatible CNN checkpoint: {weights_path}") from e
            
        self.model.eval()
        self.corrector = HandwrittenCorrector()
        if not warmup:
            return
        
        # Model Warmup to eliminate first-use inference latency
        try:
            with torch.no_grad():
                dummy = torch.zeros(1, 1, 28, 28).to(self.device)
                if self.device.type == 'cuda':
                    with torch.amp.autocast('cuda'):
                        checked_output(self.model(dummy))
                else:
                    checked_output(self.model(dummy))
            print("[+] LocalOCRRecognizer: Model warmup completed successfully.")
        except Exception as e:
            raise RuntimeError(f"CNN warmup failed: {e}") from e

    def recognize(self, roi: np.ndarray) -> LocalOCRResult:
        roi_h, roi_w = roi.shape[:2]
        thresh = binarize_roi(roi)

        # 使用形态学闭运算连接断裂的笔画以辅助寻找轮廓
        closed = close_strokes(thresh)
        
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        raw_boxes = []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            area = cv2.contourArea(cnt)
            if 40 < area < 30000 and 8 < x < roi_w - 8 and 8 < y < roi_h - 8:
                raw_boxes.append((x, y, w, h))
                
        valid_chars = segment_character_boxes(thresh, raw_boxes)
        valid_lines = group_boxes_by_reading_lines(valid_chars)
        
        character_count = len(valid_chars)
        line_count = len(valid_lines)
        
        if character_count == 0:
            return LocalOCRResult(
                raw_text="",
                character_count=0,
                line_count=0,
                corrected_text="",
                contexts=[],
                threshold=thresh,
                uncertain=[],
                boxes=[]
            )
            
        # 计算全局高度基线，防止单字符行归一化畸变产生大小写误判
        char_heights = [b[3] for b in valid_chars]
        global_median_h = float(np.median(char_heights)) if char_heights else 20.0
        max_h = max(b[3] for b in valid_chars)
        max_h = max(max_h, global_median_h * 1.2)
        
        raw_parts = []
        decoded_parts = []
        contexts = []
        uncertain_infos = []
        
        # 前置排版趋势检测
        is_vertical_layout = detect_is_vertical(valid_chars)
        
        for line_idx, line_boxes in enumerate(valid_lines):
            # 将当前行/列的字符边界框依据自适应间距切分为独立的单词
            word_groups = split_line_into_words(line_boxes, is_vertical_layout)
            
            line_raw_words = []
            line_decoded_words = []
            line_word_contexts = []
            
            for word_idx, word_boxes in enumerate(word_groups):
                word_probs = []
                word_aspect_ratios = []
                word_relative_heights = []
                
                for cx, cy, cw, ch in word_boxes:
                    char_crop = thresh[cy:cy + ch, cx:cx + cw]
                    char_norm = preprocess_for_emnist(char_crop)
                    
                    img_t = torch.from_numpy(char_norm).float().to(self.device).view(1, 1, 28, 28) / 255.0
                    img_t = (img_t - 0.1736) / 0.3317
                    
                    avg_prob = predict_with_tta(self.model, img_t, self.device)
                    prob_vec = checked_output(avg_prob).squeeze(0)
                    
                    ar = cw / float(ch)
                    rh = ch / float(max_h)
                    
                    word_probs.append(prob_vec)
                    word_aspect_ratios.append(ar)
                    word_relative_heights.append(rh)
                    
                    top3_vals, top3_indices = torch.topk(prob_vec, 3)
                    val1, val2 = top3_vals[0].item(), top3_vals[1].item()
                    if val1 < 0.80 or (val1 - val2) < 0.20:
                        opts = ", ".join(f"'{label_map[top3_indices[i].item()]}' ({top3_vals[i].item():.1%})" for i in range(3))
                        uncertain_info = f"Line {line_idx+1} Word #{word_idx+1} Char #{len(word_probs)}: {opts}"
                        uncertain_infos.append(uncertain_info)
                
                # 按单词粒度执行词典概率检索与纠错
                raw_word, decoded_word, word_context = self.corrector.decode_sequence(
                    word_probs, word_aspect_ratios, word_relative_heights
                )
                line_raw_words.append(raw_word)
                line_decoded_words.append(decoded_word)
                if word_context != "neutral":
                    line_word_contexts.append(word_context)
            
            # 按版式拼接单词：竖排版用换行符，横排版用空格
            word_joiner = "\n" if is_vertical_layout else " "
            raw_parts.append(word_joiner.join(line_raw_words))
            decoded_parts.append(word_joiner.join(line_decoded_words))
            
            if line_word_contexts:
                from collections import Counter
                contexts.append(Counter(line_word_contexts).most_common(1)[0][0])
            else:
                contexts.append("neutral")
                
        # 按照竖排用换行、横排用空格的版式连接各个段落/列
        final_joiner = "\n" if is_vertical_layout else " "
        raw_result = final_joiner.join(raw_parts)
        final_result = final_joiner.join(decoded_parts)
        
        return LocalOCRResult(
            raw_result,
            character_count,
            line_count,
            final_result,
            contexts,
            thresh,
            uncertain_infos,
            valid_chars
        )
