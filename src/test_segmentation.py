import os
import sys

import cv2
import numpy as np

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.append(project_root)

from src.local_ocr import (
    binarize_roi,
    contour_boxes_in_band,
    find_text_line_bands,
    group_boxes_by_reading_lines,
    merge_bounding_boxes,
    segment_character_boxes,
    should_merge,
    split_wide_box,
)


def test_merge_is_symmetric_for_distant_and_broken_strokes():
    thin, far = (20, 100, 5, 50), (310, 100, 36, 50)
    for a, b in ((thin, far), (far, thin)):
        assert not should_merge(a, b)
        assert merge_bounding_boxes([a, b], 420) == [thin, far]

    # A broken stem and a detached dot directly above it still belong together.
    parts = [(20, 100, 5, 5), (20, 111, 5, 39)]
    for a, b in (parts, parts[::-1]):
        assert should_merge(a, b)
        assert merge_bounding_boxes([a, b], 420) == [thin]


def test_line_height_protects_thin_letters_but_not_short_noise():
    letters = [(10, 50, 36, 50), (65, 51, 5, 49), (76, 50, 35, 50)]
    noise = [(135, 55, 5, 8), (160, 61, 6, 7)]
    for boxes in (letters + noise, noise + letters[::-1]):
        assert merge_bounding_boxes(boxes, 420) == letters
    # A shorter stroke next to the base may still be a detached fragment.
    assert should_merge((65, 55, 5, 18), letters[2])


def test_synthetic_thin_letters_survive_segmentation():
    for word in ("INPUT", "HIT", "KIT"):
        binary = np.zeros((420, 420), dtype=np.uint8)
        cv2.putText(binary, word, (25, 190), cv2.FONT_HERSHEY_SIMPLEX, 2.2, 255, 4)
        boxes = segment_character_boxes(binary, [], 420)
        assert len(boxes) == len(word), (word, boxes)
        assert boxes[word.index("I")][2] <= 6


def test_two_pixel_baseline_shift_keeps_distant_letters_separate():
    for shift in (0, 2):
        binary = np.zeros((420, 420), dtype=np.uint8)
        for x, y, letter in ((25, 190 + shift, "I"), (305, 190, "N")):
            cv2.putText(binary, letter, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 2.2, 255, 4)
        boxes = segment_character_boxes(binary, [], 420)
        assert len(boxes) == 2 and boxes[1][0] - boxes[0][0] > 250, boxes


def test_wide_connected_box_splitting():
    binary = np.zeros((48, 112), dtype=np.uint8)
    x0, y0, char_w, gap, h = 8, 8, 10, 8, 30
    for i in range(5):
        left = x0 + i * (char_w + gap)
        cv2.rectangle(binary, (left, y0), (left + char_w - 1, y0 + h - 1), 255, -1)

    raw_boxes = [(x0, y0, 5 * char_w + 4 * gap, h)]
    boxes = segment_character_boxes(binary, raw_boxes, box_size=112)

    assert len(boxes) == 5, f"expected 5 split boxes, got {len(boxes)}: {boxes}"
    assert boxes == sorted(boxes, key=lambda b: b[0])


def test_width_estimate_cannot_split_a_closed_glyph_twice():
    # A wide box suggests three characters, but the L and the oval have
    # only one low-ink boundary. The second cut would cross both strokes.
    binary = np.zeros((52, 73), dtype=np.uint8)
    binary[:, :6] = 255
    binary[-6:, :32] = 255
    cv2.ellipse(binary, (53, 26), (15, 22), 0, 0, 360, 255, 6)
    binary[44, 29:46] = 255
    parts = split_wide_box(binary, (0, 0, 73, 52))
    assert len(parts) == 2, parts
    assert parts[1][0] <= 35 and parts[1][0] + parts[1][2] >= 71, parts


def test_wide_remainder_still_accepts_a_weaker_second_cut():
    binary = np.zeros((48, 92), dtype=np.uint8)
    binary[:, :26] = 255
    binary[:, 31:61] = 255
    binary[:, 68:] = 255
    binary[20, :] = 255
    binary[15:27, 61:68] = 255
    parts = split_wide_box(binary, (0, 0, 92, 48))
    assert len(parts) == 3, parts


def test_multiline_reading_order():
    boxes = [
        (40, 50, 10, 20),
        (10, 50, 10, 20),
        (35, 10, 10, 20),
        (5, 10, 10, 20),
    ]
    lines = group_boxes_by_reading_lines(boxes)

    assert lines == [
        [(5, 10, 10, 20), (35, 10, 10, 20)],
        [(10, 50, 10, 20), (40, 50, 10, 20)],
    ]


def test_single_large_contour_is_split_into_lines():
    binary = np.zeros((150, 120), dtype=np.uint8)
    y_positions = [10, 43, 76, 109]
    for y in y_positions:
        for x in [10, 32, 54, 76]:
            cv2.rectangle(binary, (x, y), (x + 9, y + 19), 255, -1)

    raw_boxes = [(8, 8, 88, 124)]
    boxes = segment_character_boxes(binary, raw_boxes, box_size=150)
    lines = group_boxes_by_reading_lines(boxes)

    assert len(lines) == 4, f"expected 4 text lines, got {len(lines)}: {lines}"
    assert all(len(line) == 4 for line in lines), f"expected 4 chars per line, got {lines}"


def test_crops_remain_aligned_to_binary_foreground():
    for glyph in ("r", "I", "s", "d"):
        binary = np.zeros((420, 420), dtype=np.uint8)
        cv2.putText(binary, glyph, (30, 180), cv2.FONT_HERSHEY_SIMPLEX, 2.2, 255, 4, cv2.LINE_AA)
        binary = (binary > 127).astype(np.uint8) * 255
        assert segment_character_boxes(binary, [], 420) == [cv2.boundingRect(binary)], glyph


def test_dotted_stems_cross_bands_but_ignore_isolated_specks():
    for glyph in ("i", "j"):
        binary = np.zeros((420, 420), dtype=np.uint8)
        cv2.putText(binary, glyph, (30, 180), cv2.FONT_HERSHEY_SIMPLEX, 2.2, 255, 4)
        box = cv2.boundingRect(binary)
        binary[121:124, 190:193] = 255
        assert segment_character_boxes(binary, [], 420) == [box], glyph


def test_wide_arch_strokes_are_not_intercharacter_gaps():
    for word in ("m", "aim", "mimic", "jump"):
        binary = np.zeros((420, 420), dtype=np.uint8)
        cv2.putText(binary, word, (30, 180), cv2.FONT_HERSHEY_SIMPLEX, 2.2, 255, 4)
        boxes = segment_character_boxes(binary, [], 420)
        assert len(boxes) == len(word), (word, boxes)
        assert boxes[word.index("m")][2] > 45


def test_wide_handwritten_strokes_stay_together():
    # A long top bar, a short hook and a solid base are not separators.
    for points in (
        [(6, 7), (45, 7), (18, 33)],
        [(6, 23), (11, 32), (34, 32), (42, 26), (42, 6)],
        [(6, 6), (6, 31), (45, 31), (45, 6)],
    ):
        binary = np.zeros((42, 55), dtype=np.uint8)
        cv2.polylines(binary, [np.array(points, np.int32)], False, 255, 6)
        box = cv2.boundingRect(binary)
        assert split_wide_box(binary, box) == [box], points


def test_offset_dot_and_tilted_stem_can_share_one_box():
    binary = np.zeros((298, 298), dtype=np.uint8)
    binary[126:138, 148:157] = 255
    binary[149:172, 141:151] = 255
    assert segment_character_boxes(binary, [], 298) == [cv2.boundingRect(binary)]


def test_nearby_full_height_strokes_are_not_fragments():
    boxes = [(70, 120, 5, 28), (77, 120, 19, 28)]
    for a, b in (boxes, boxes[::-1]):
        assert not should_merge(a, b)
        assert merge_bounding_boxes([a, b], 420) == boxes


def test_uniform_light_background_keeps_strokes_and_counters():
    roi = np.full((298, 298, 3), 255, np.uint8)
    cv2.rectangle(roi, (113, 110), (179, 189), (0, 0, 0), 16)
    mask = binarize_roi(roi)
    assert np.all(mask[110:190, 113] == 255)
    assert not mask[128:172, 130:160].any()


def test_compact_neighboring_glyphs_still_split():
    for word in ("A0", "ABC", "LO", "123"):
        for bg in (0, 255):
            roi = np.full((298, 298, 3), bg, np.uint8)
            cv2.putText(roi, word, (60, 160), cv2.FONT_HERSHEY_SIMPLEX,
                        298 / 250, (255 - bg,) * 3, 3, cv2.LINE_AA)
            boxes = segment_character_boxes(binarize_roi(roi), [], 298)
            assert len(boxes) == len(word), (word, bg, boxes)


def test_rectangular_bounds_and_line_bands_on_light_and_dark():
    # Wide (160/192/256 x 420) and square (420 x 420) with legacy height arg or omitted box_size.
    for h in (160, 192, 256, 420):
        for bg in (0, 255):
            roi = np.full((h, 420, 3), bg, np.uint8)
            y = h // 2 + 25
            cv2.putText(roi, "2", (40, y), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (255 - bg,) * 3, 4, cv2.LINE_AA)
            cv2.putText(roi, "2", (320, y), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (255 - bg,) * 3, 4, cv2.LINE_AA)
            binary = binarize_roi(roi)
            bands = find_text_line_bands(binary)
            assert len(bands) == 1, (h, bg, bands)
            boxes_legacy = segment_character_boxes(binary, [], h)
            boxes_default = segment_character_boxes(binary, [])
            assert len(boxes_legacy) == 2 and boxes_legacy == boxes_default, (h, bg, boxes_legacy)
            assert boxes_legacy[0][0] < 80 and boxes_legacy[1][0] > 300

    # Dotted stems across wide rectangle on both polarities.
    for bg in (0, 255):
        roi = np.full((160, 420, 3), bg, np.uint8)
        cv2.putText(roi, "i", (40, 110), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (255 - bg,) * 3, 4, cv2.LINE_AA)
        cv2.putText(roi, "j", (340, 110), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (255 - bg,) * 3, 4, cv2.LINE_AA)
        boxes = segment_character_boxes(binarize_roi(roi), [])
        assert len(boxes) == 2 and boxes[0][0] < 80 and boxes[1][0] > 300, (bg, boxes)

    # Tall multi-line rectangle and border-margin filtering per axis.
    tall_binary = np.zeros((420, 160), dtype=np.uint8)
    tall_binary[50:100, 158:160] = 255  # touches right edge (x >= w - 2)
    tall_binary[50:100, 50:80] = 255
    tall_binary[300:350, 50:80] = 255
    assert contour_boxes_in_band(tall_binary, 40, 110) == [(50, 50, 30, 50)]
    tall_boxes = segment_character_boxes(tall_binary, [])
    assert tall_boxes == [(50, 50, 30, 50), (50, 300, 30, 50)], tall_boxes

    wide_binary = np.zeros((160, 420), dtype=np.uint8)
    wide_binary[158:160, 300:350] = 255  # touches bottom edge (y >= h - 2)
    wide_binary[50:100, 300:330] = 255
    assert contour_boxes_in_band(wide_binary, 40, 159) == [(300, 50, 30, 50)]


if __name__ == "__main__":
    test_merge_is_symmetric_for_distant_and_broken_strokes()
    test_line_height_protects_thin_letters_but_not_short_noise()
    test_synthetic_thin_letters_survive_segmentation()
    test_two_pixel_baseline_shift_keeps_distant_letters_separate()
    test_wide_connected_box_splitting()
    test_width_estimate_cannot_split_a_closed_glyph_twice()
    test_wide_remainder_still_accepts_a_weaker_second_cut()
    test_multiline_reading_order()
    test_single_large_contour_is_split_into_lines()
    test_crops_remain_aligned_to_binary_foreground()
    test_dotted_stems_cross_bands_but_ignore_isolated_specks()
    test_wide_arch_strokes_are_not_intercharacter_gaps()
    test_wide_handwritten_strokes_stay_together()
    test_offset_dot_and_tilted_stem_can_share_one_box()
    test_nearby_full_height_strokes_are_not_fragments()
    test_uniform_light_background_keeps_strokes_and_counters()
    test_compact_neighboring_glyphs_still_split()
    test_rectangular_bounds_and_line_bands_on_light_and_dark()
    print("[+] segmentation tests passed")
