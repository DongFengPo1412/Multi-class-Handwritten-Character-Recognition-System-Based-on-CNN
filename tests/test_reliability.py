import tempfile
import os
from contextlib import contextmanager
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
from PIL import Image

from src.local_ocr import LocalOCRRecognizer
from src.model import HandwrittenCNN
from src.corrector import HandwrittenCorrector, char_to_idx
from src.utils import split_train_validation, get_dataloaders


@contextmanager
def retained_test_directory():
    root = Path(os.environ.get('OCR_TEST_TMP', Path.home() / '.codex/cache/tasks/ocr-tests'))
    root.mkdir(parents=True, exist_ok=True)
    yield tempfile.mkdtemp(dir=root)


class FakeEMNIST:
    def __init__(self, root, split, train, download, transform): self.transform = transform
    def __len__(self): return 100
    def __getitem__(self, index):
        return self.transform(Image.new('L', (28, 28), color=index)), index


class ReliabilityTests(unittest.TestCase):
    def test_missing_checkpoint_refuses_inference(self):
        with retained_test_directory() as d:
            with self.assertRaises(FileNotFoundError):
                LocalOCRRecognizer(Path(d)/'missing.pth', device='cpu', warmup=False)

    def test_corrupt_checkpoint_refuses_inference(self):
        with retained_test_directory() as d:
            p = Path(d)/'broken.pth'; p.write_bytes(b'not a state dictionary')
            with self.assertRaises(RuntimeError): LocalOCRRecognizer(p, device='cpu', warmup=False)

    def test_compatible_state_dict_loads_in_eval_mode(self):
        # Random fixture tests loading/schema only, not recognition accuracy.
        with retained_test_directory() as d:
            p = Path(d)/'fixture.pth'; torch.save(HandwrittenCNN(62).state_dict(), p)
            r = LocalOCRRecognizer(p, device='cpu', warmup=False)
            self.assertFalse(r.model.training)

    def test_split_is_disjoint_complete_and_reproducible(self):
        a, b = split_train_validation(list(range(100)), list(range(100)), seed=42)
        a2, b2 = split_train_validation(list(range(100)), list(range(100)), seed=42)
        self.assertFalse(set(a.indices) & set(b.indices))
        self.assertEqual(set(a.indices) | set(b.indices), set(range(100)))
        self.assertEqual(a.indices, a2.indices); self.assertEqual(b.indices, b2.indices)

    def test_validation_has_clean_separate_transform(self):
        with patch('src.utils.datasets.EMNIST', FakeEMNIST):
            train, val, test = get_dataloaders(num_workers=0, download=False)
        self.assertIsNot(train.dataset.dataset, val.dataset.dataset)
        self.assertEqual(len(val.dataset.dataset.transform.transforms), 3)
        self.assertTrue(torch.equal(val.dataset[0][0], val.dataset[0][0]))

    def test_incompatible_dataset_views_rejected(self):
        with self.assertRaises(ValueError): split_train_validation([1], [1, 2])

    def test_dictionary_pruning_is_used_for_scoring(self):
        c = HandwrittenCorrector(); c.words_by_len = {2:['aa','zz']}; c.dictionary = {'aa','zz'}
        c.word_compatibility_score = lambda raw, word: 0 if word == 'aa' else -9999
        p = torch.full((62,), .001); p[char_to_idx['a']] = .15; p[char_to_idx['z']] = .65
        result, _ = c.joint_probability_decode([p,p], raw_str='aa')
        self.assertEqual(result.lower(), 'aa')


class SequenceAndFrameTests(unittest.TestCase):
    def test_numeric_sequences_never_trigger_plate_masks(self):
        corrector = HandwrittenCorrector()
        for length in (6, 7, 8):
            for prefix in range(100):
                text = f"{prefix:02}" + "8" * (length - 2)
                probs = torch.full((length, 62), .001 / 61)
                for row, digit in zip(probs, text):
                    row[char_to_idx[digit]] = .999
                self.assertEqual(corrector.decode_sequence(list(probs), [.6]*length, [1.]*length),
                                 (text, text, "numeric"))

    def test_narrow_digits_keep_pitch_but_allow_word_breaks(self):
        from src.local_ocr import split_line_into_words
        boxes = [(50, 137, 15, 52), (88, 137, 36, 52), (134, 137, 37, 52),
                 (215, 137, 15, 52), (261, 137, 15, 52)]
        self.assertEqual(split_line_into_words(boxes, False), [boxes[:3], boxes[3:]])

    def test_live_preview_matches_recognition_on_light_and_dark_backgrounds(self):
        import cv2
        import numpy as np
        from unittest.mock import Mock
        from desktop_app import OCRDesktopApp

        app = OCRDesktopApp.__new__(OCRDesktopApp)
        app.root, app.capture, app.video_label = Mock(), Mock(), Mock()
        app.video_label.winfo_width.return_value = 700
        app.video_label.winfo_height.return_value = 700
        app.render_preview = Mock()
        app.closed = app.camera_unavailable = app.frozen = False
        recognizer = LocalOCRRecognizer.__new__(LocalOCRRecognizer)
        for background, ink in [(50, 240), (240, 50)]:
            with self.subTest(background=background):
                frame = np.full((700, 700, 3), background, dtype=np.uint8)
                cv2.putText(frame, "ABC", (185, 320), cv2.FONT_HERSHEY_SIMPLEX,
                            2.2, (ink,) * 3, 2, cv2.LINE_AA)
                app.capture.read.return_value = (True, frame)
                with patch("desktop_app.cv_to_photo"):
                    app.update_camera()
                # Capture the actual recognition mask without requiring weights.
                with patch("src.local_ocr.segment_character_boxes", return_value=[]):
                    result = recognizer.recognize(app.current_roi)
                self.assertGreater(np.count_nonzero(result.threshold), 0)
                self.assertEqual(result.threshold[0, 0], 0)
                np.testing.assert_array_equal(app.preview_source, 255 - result.threshold)

    def test_lost_camera_drops_old_frame_and_resumes_with_fresh_pixels(self):
        import cv2
        import numpy as np
        from unittest.mock import Mock
        from desktop_app import OCRDesktopApp

        for failure in (cv2.error("device lost"), OSError("read failed"), (False, None),
                        (True, None), (True, np.empty((0, 0, 3), np.uint8))):
            with self.subTest(failure=type(failure).__name__):
                app = OCRDesktopApp.__new__(OCRDesktopApp)
                app.closed = app.camera_unavailable = app.frozen = app.baidu_enabled = False
                app.pending = None
                for name in ("root", "capture", "video_label", "preview_label", "status_badge",
                             "executor", "recognize_button", "add_log", "raw_card", "corrected_card", "baidu_card"):
                    setattr(app, name, Mock())
                for label in (app.video_label, app.preview_label):
                    label.winfo_width.return_value = label.winfo_height.return_value = 100
                first = np.zeros((100, 100, 3), np.uint8)
                new = np.full_like(first, 95)
                app.capture.read.side_effect = [(True, first), failure, (True, new)]
                with patch("desktop_app.cv_to_photo"), patch("desktop_app.cv_to_preview_photo"):
                    app.update_camera()
                    app.update_camera()
                    app.render_preview()
                    app.start_recognition()
                    app.executor.submit.assert_not_called()
                    self.assertIsNone(app.current_frame)
                    self.assertIsNone(app.current_roi)
                    self.assertIsNone(app.preview_source)
                    app.video_label.configure.assert_called_with(image="")
                    app.preview_label.configure.assert_called_with(image="")
                    self.assertEqual(app.root.after.call_count, 2)
                    app.update_camera()
                    self.assertFalse(app.camera_unavailable)
                    app.start_recognition()
                    app.executor.submit.assert_called_once()
                    np.testing.assert_array_equal(app.executor.submit.call_args.args[1], new[19:81, 19:81])
                    app.close()
                    app.update_camera()
                    self.assertEqual(app.root.after.call_count, 3)

    def test_resuming_drops_late_results(self):
        from concurrent.futures import Future
        from unittest.mock import Mock
        from desktop_app import OCRDesktopApp
        app = OCRDesktopApp.__new__(OCRDesktopApp)
        app.root, app.status_badge, app.recognize_button = Mock(), Mock(), Mock()
        app.show_result, app.add_log = Mock(), Mock()
        app.raw_card, app.corrected_card, app.baidu_card = Mock(), Mock(), Mock()
        app.frozen = True
        app.cloud_cancel = None
        first = app.pending = Future()
        first.set_running_or_notify_cancel()
        app.start_recognition()
        first.set_result(("old", None, ""))
        app.poll_result()
        app.show_result.assert_not_called()
        app.frozen = True
        app.pending = Future()
        app.pending.set_result(("new", None, ""))
        app.poll_result()
        app.show_result.assert_called_once_with("new", None, "")

    def test_rectangular_wide_and_tall_inputs_preserve_all_characters(self):
        import cv2
        import numpy as np
        from unittest.mock import Mock

        recognizer = LocalOCRRecognizer.__new__(LocalOCRRecognizer)
        recognizer.device = torch.device("cpu")
        recognizer.model = Mock()
        recognizer.corrector = HandwrittenCorrector()
        prob = torch.full((1, 62), 1e-4)
        prob[0, char_to_idx["2"]] = 0.99

        with patch("src.local_ocr.predict_with_tta", return_value=prob):
            # Wide rectangles (420 x {160, 192, 256}) and square control (420 x 420)
            # on both dark and light backgrounds must retain both left and right glyphs.
            for height in (160, 192, 256, 420):
                for background in (0, 255):
                    with self.subTest(mode="wide_single_line", height=height, background=background):
                        roi = np.full((height, 420, 3), background, np.uint8)
                        baseline_y = height // 2 + 25
                        ink = (255 - background,) * 3
                        cv2.putText(roi, "2", (40, baseline_y), cv2.FONT_HERSHEY_SIMPLEX, 2.0, ink, 4, cv2.LINE_AA)
                        cv2.putText(roi, "2", (320, baseline_y), cv2.FONT_HERSHEY_SIMPLEX, 2.0, ink, 4, cv2.LINE_AA)
                        result = recognizer.recognize(roi)
                        self.assertEqual(result.character_count, 2, result.boxes)
                        self.assertEqual(result.line_count, 1)
                        self.assertEqual(len(result.boxes), 2)
                        self.assertLess(result.boxes[0][0], 80)
                        self.assertGreater(result.boxes[1][0], 300)

            # Tall rectangles (single-line and multi-line) on dark and light backgrounds.
            for width in (160, 192, 256):
                for background in (0, 255):
                    ink = (255 - background,) * 3
                    with self.subTest(mode="tall_single_line", width=width, background=background):
                        roi = np.full((420, width, 3), background, np.uint8)
                        cv2.putText(roi, "2", (20, 225), cv2.FONT_HERSHEY_SIMPLEX, 1.5, ink, 3, cv2.LINE_AA)
                        cv2.putText(roi, "2", (width - 55, 225), cv2.FONT_HERSHEY_SIMPLEX, 1.5, ink, 3, cv2.LINE_AA)
                        result = recognizer.recognize(roi)
                        self.assertEqual(result.character_count, 2, result.boxes)
                        self.assertEqual(result.line_count, 1)

                    with self.subTest(mode="tall_multi_line", width=width, background=background):
                        roi = np.full((420, width, 3), background, np.uint8)
                        cx = width // 2 - 20
                        cv2.putText(roi, "2", (cx, 90), cv2.FONT_HERSHEY_SIMPLEX, 2.0, ink, 4, cv2.LINE_AA)
                        cv2.putText(roi, "2", (cx, 360), cv2.FONT_HERSHEY_SIMPLEX, 2.0, ink, 4, cv2.LINE_AA)
                        result = recognizer.recognize(roi)
                        self.assertEqual(result.character_count, 2, result.boxes)
                        self.assertEqual(result.line_count, 2)
                        self.assertLess(result.boxes[0][1], 100)
                        self.assertGreater(result.boxes[1][1], 280)

            # Wide multi-line on both polarities.
            for background in (0, 255):
                with self.subTest(mode="wide_multi_line", background=background):
                    roi = np.full((192, 420, 3), background, np.uint8)
                    ink = (255 - background,) * 3
                    for y in (65, 165):
                        cv2.putText(roi, "2", (40, y), cv2.FONT_HERSHEY_SIMPLEX, 1.5, ink, 3, cv2.LINE_AA)
                        cv2.putText(roi, "2", (320, y), cv2.FONT_HERSHEY_SIMPLEX, 1.5, ink, 3, cv2.LINE_AA)
                    result = recognizer.recognize(roi)
                    self.assertEqual(result.character_count, 4, result.boxes)
                    self.assertEqual(result.line_count, 2)

            # Fallback raw_boxes path in recognize() must also filter x by width, not height.
            roi = np.full((160, 420, 3), 0, np.uint8)
            cv2.putText(roi, "2", (40, 105), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (255, 255, 255), 4, cv2.LINE_AA)
            cv2.putText(roi, "2", (320, 105), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (255, 255, 255), 4, cv2.LINE_AA)
            with patch("src.local_ocr.find_text_line_bands", return_value=[]):
                result = recognizer.recognize(roi)
            self.assertEqual(result.character_count, 2, result.boxes)
            self.assertGreater(result.boxes[1][0], 300)


if __name__ == '__main__': unittest.main()
