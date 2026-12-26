"""No camera, credentials or network needed for these checks."""
from concurrent.futures import ThreadPoolExecutor
from threading import Event
import unittest
from contextlib import redirect_stderr, redirect_stdout
import io
import runpy
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np
import requests
import torch

from desktop_app import OCRDesktopApp
from src.baidu_ocr import BaiduOCRClient, BaiduOCRUnavailable
from src.corrector import HandwrittenCorrector, char_to_idx


class CloudTests(unittest.TestCase):
    def setUp(self):
        self.roi = np.zeros((16, 16, 3), np.uint8)
        with patch.dict("os.environ", BAIDU_OCR_API_KEY="fake-client",
                        BAIDU_OCR_SECRET_KEY="fake-secret"):
            self.client = BaiduOCRClient()

    @patch("desktop_app.BaiduOCRClient")
    def test_offline_shortcut_cannot_enable_cloud(self, client):
        for phase in ("credentials", "token"):
            with self.subTest(phase=phase):
                client.reset_mock(side_effect=True)
                failure = BaiduOCRUnavailable("unavailable")
                if phase == "credentials":
                    client.side_effect = failure
                else:
                    client.return_value.ensure_ready.side_effect = failure
                app = OCRDesktopApp.__new__(OCRDesktopApp)
                app.baidu_badge, app.baidu_button, app.baidu_card = Mock(), Mock(), Mock()
                app.baidu_enabled = True
                app.initialize_baidu()
                app.toggle_baidu()
                self.assertFalse(app.baidu_enabled)
                self.assertIsNone(app.baidu_client)
                self.assertEqual(app.baidu_badge.configure.call_args.kwargs["text"], "BAIDU OFFLINE")
                self.assertEqual(app.baidu_button.configure.call_args.kwargs["state"], "disabled")

    def test_cancel_before_local_completion(self):
        for action in ("unfreeze", "switch_camera", "close", "toggle_twice", "unchanged"):
            with self.subTest(action=action), ThreadPoolExecutor(max_workers=1) as worker:
                started, proceed = Event(), Event()

                def recognize(roi):
                    started.set()
                    self.assertTrue(proceed.wait(3))
                    return "local"

                app = OCRDesktopApp.__new__(OCRDesktopApp)
                app.pending = app.cloud_cancel = None
                app.executor, app.current_roi, app.frozen = worker, self.roi, False
                app.baidu_enabled = True
                app.camera_indices, app.camera_position = [0, 1], 0
                for name in ("root", "capture", "open_camera", "recognize_button", "status_badge",
                             "add_log", "camera_badge", "baidu_button", "baidu_badge", "baidu_client",
                             "raw_card", "corrected_card", "baidu_card"):
                    setattr(app, name, Mock())
                app.recognizer = Mock(recognize=recognize)
                app.start_recognition()
                future = app.pending
                try:
                    self.assertTrue(started.wait(3))
                    if action == "toggle_twice":
                        app.toggle_baidu()
                        app.toggle_baidu()
                    elif action != "unchanged":
                        getattr(app, action)()
                    if action == "unfreeze":
                        # Resuming alone cannot submit the old pixels a second time.
                        app.start_recognition()
                        self.assertIsNone(app.pending)
                        # A new capture must not clear the old token.
                        app.current_roi = self.roi.copy()
                        app.start_recognition()
                finally:
                    proceed.set()
                result = future.result(timeout=3)
                if action == "unfreeze":
                    app.pending.result(timeout=3)
                expected = int(action in ("unfreeze", "unchanged"))
                self.assertEqual(app.baidu_client.recognize_ndarray.call_count, expected)
                if action != "unchanged":
                    self.assertEqual(result, ("local", None, ""))

    @patch("src.baidu_ocr.requests.post")
    def test_cancel_during_encoding(self, post):
        self.client.access_token = "fake-token"
        cancel = Event()
        encoded = cv2.imencode(".jpg", self.roi)

        def encode(*args):
            cancel.set()
            return encoded

        with patch("src.baidu_ocr.cv2.imencode", side_effect=encode):
            self.assertIsNone(self.client.recognize_ndarray(self.roi, cancel=cancel))
        post.assert_not_called()

    @patch("src.baidu_ocr.requests.post")
    def test_http_error_hides_query_parameters(self, post):
        response = requests.Response()
        response.status_code = 503
        response.url = "https://example.invalid/?client_secret=fake-secret&access_token=fake-token"
        post.return_value = response
        for token in (None, "fake-token"):
            self.client.access_token = token
            with self.assertRaises(BaiduOCRUnavailable) as caught:
                self.client.recognize_ndarray(self.roi)
            self.assertIn("HTTP 503", str(caught.exception))
            self.assertNotIn("fake-", str(caught.exception))
            self.assertNotIn("https", str(caught.exception))

    def test_example_scripts_do_not_print_credentials(self):
        examples = Path(__file__).resolve().parents[1] / "baiduocr"
        with patch.dict("os.environ", BAIDU_OCR_API_KEY="fake-key", BAIDU_OCR_SECRET_KEY="fake-secret"):
            for script in ("获取AccessTokendemo.py", "手写字体识别demo.py", "baidu_ocr.py"):
                output = io.StringIO()
                with self.subTest(script=script), redirect_stdout(output), redirect_stderr(output), \
                        patch("sys.argv", [script, "input.jpg"]), patch("requests.request") as call, \
                        patch("requests.post", side_effect=requests.Timeout("fake-secret")):
                    call.return_value.json.return_value = {"access_token": "fake-token"}
                    call.return_value.text = "fake-token"
                    try:
                        runpy.run_path(str(examples / script), run_name="__main__")
                    except SystemExit as exc:
                        self.assertNotIn("fake-", str(exc))
                    self.assertNotIn("fake-", output.getvalue())

    @patch("src.baidu_ocr.requests.post")
    def test_response_diagnostics_are_not_echoed(self, post):
        post.return_value.json.return_value = {
            "error_code": 42, "error_msg": "fake-token", "error_description": "fake-secret"
        }
        for token in (None, "fake-token"):
            self.client.access_token = token
            with self.assertRaises(BaiduOCRUnavailable) as caught:
                self.client.recognize_ndarray(self.roi)
            self.assertNotIn("fake-", str(caught.exception))


class IdentifierTests(unittest.TestCase):
    def test_seven_character_plate_prefix_disambiguation(self):
        decoder = HandwrittenCorrector()
        for raw, expected in (("AB12345", "license_plate_no_cn"),
                              ("ab12C34", "license_plate_no_cn"),
                              ("8B10850", "license_plate"),
                              ("AB123456", "license_plate"),
                              ("B12345", "license_plate_no_cn"),
                              ("8012345", "numeric")):
            with self.subTest(raw=raw):
                self.assertEqual(decoder.detect_pattern(raw), expected)
        probs = torch.ones((7, 62))
        for raw in ("AB12345", "8B10850"):
            masked = decoder.apply_pattern_mask(probs, decoder.detect_pattern(raw))
            self.assertEqual(masked[0][char_to_idx["8"]].item() > 0, raw == "8B10850")
            self.assertEqual(masked[1][char_to_idx["8"]].item(), 0)
            self.assertGreater(masked[1][char_to_idx["B"]].item(), 0)

    def test_strong_mixed_identifiers_are_not_masked(self):
        decoder = HandwrittenCorrector()
        for text in ("888888A", "888888X", "888888Y", "123456A", "A1234567", "12345X",
                     "STM32", "USB3", "LED5", "ESP32", "HELL0"):
            with self.subTest(text=text):
                probs = torch.full((len(text), 62), 0.001 / 61)
                for p, ch in zip(probs, text):
                    p[char_to_idx[ch]] = 0.999
                raw, decoded, _ = decoder.decode_sequence(list(probs), [.6]*len(text), [1.]*len(text))
                self.assertEqual((raw, decoded), (text, text))

    def test_neutral_geometry_alone_must_not_swap_digits_and_letters(self):
        decoder = HandwrittenCorrector()
        for text in ("A0", "T10", "AB10", "L0", "A1", "3O"):
            source = text[-1]
            target = {"0": "O", "1": "I", "O": "0"}[source]
            aspect = .35 if source == "O" else .6
            for confidence in (.95, .56):
                with self.subTest(text=text, confidence=confidence):
                    probs = torch.zeros((len(text), 62))
                    for p, ch in zip(probs, text):
                        p[char_to_idx[ch]] = 1.
                    probs[-1, char_to_idx[source]] = confidence
                    probs[-1, char_to_idx[target]] = 1. - confidence
                    raw, decoded, _ = decoder.decode_sequence(list(probs), [aspect]*len(text), [1.]*len(text))
                    self.assertEqual((raw, decoded), (text, text))

    def test_neutral_round_letter_needs_shape_and_original_support(self):
        decoder = HandwrittenCorrector()
        for width, support, expected in ((.82, .30, "AO"), (.72, .30, "A0"), (.82, .18, "A0")):
            with self.subTest(width=width, support=support):
                probs = torch.zeros((2, 62))
                probs[0, char_to_idx["A"]] = 1.
                probs[1, char_to_idx["0"]] = 1. - support
                probs[1, char_to_idx["O"]] = support
                raw, decoded, _ = decoder.decode_sequence(list(probs), [.6, width], [1., 1.])
                self.assertEqual((raw, decoded), ("A0", expected))

    def test_neutral_word_requires_original_evidence_before_folding_digits(self):
        decoder = HandwrittenCorrector()
        for support, expected in ((0., "he110"), (.05, "he110"), (.2, "hello")):
            with self.subTest(support=support):
                probs = torch.zeros((5, 62))
                for p, source, target in zip(probs, "he110", "hello"):
                    p[char_to_idx[source]] = 1. - support
                    p[char_to_idx[target]] += support
                raw, decoded, _ = decoder.decode_sequence(
                    list(probs), [.6, .6, .3, .3, .6], [1., .7, 1., 1., .7])
                self.assertEqual((raw, decoded), ("he110", expected))

    def test_mixed_word_needs_lexicon_and_original_probability_support(self):
        decoder = HandwrittenCorrector()
        for text, letter, support, expected in (("HELL0", "O", .25, "HELLO"),
                                                ("HELL0", "O", .02, "HELL0"),
                                                ("USB3", "B", .25, "USB3")):
            with self.subTest(text=text, support=support):
                probs = torch.zeros((len(text), 62))
                for p, ch in zip(probs, text):
                    p[char_to_idx[ch]] = 1.
                probs[-1, char_to_idx[text[-1]]] = .65
                probs[-1, char_to_idx[letter]] = support
                probs[-1, char_to_idx["7"]] = .35 - support
                raw, decoded, _ = decoder.decode_sequence(list(probs), [.6]*len(text), [1.]*len(text))
                self.assertEqual((raw, decoded), (text, expected))

    def test_letter_only_correction_requires_original_support(self):
        decoder = HandwrittenCorrector()
        for source, upper, lower, expected in (
            (.972, .0002, 0., "ETHER"),
            (.90, .10, 0., "ETHER"),
            (.83, .05, .01, "ETHER"),
            (.80, .055, .065, "OTHER"),
            (.70, .18, .05, "OTHER"),
        ):
            with self.subTest(source=source, upper=upper, lower=lower):
                probs = torch.zeros((5, 62))
                for p, ch in zip(probs, "ETHER"):
                    p[char_to_idx[ch]] = 1.
                probs[0, char_to_idx["E"]] = source
                probs[0, char_to_idx["O"]] = upper
                probs[0, char_to_idx["o"]] = lower
                probs[0, char_to_idx["X"]] = max(0., 1. - source - upper - lower)
                raw, decoded, _ = decoder.decode_sequence(list(probs), [.6]*5, [1.]*5)
                self.assertEqual((raw, decoded), ("ETHER", expected))

    def test_nearly_empty_mask_cannot_invent_a_letter(self):
        decoder = HandwrittenCorrector()
        probs = torch.zeros((7, 62))
        for p, ch in zip(probs, "888888A"):
            p[char_to_idx[ch]] = 1.
        probs[1, char_to_idx["8"]] = .78
        probs[1, char_to_idx["3"]] = .20
        probs[1, char_to_idx["B"]] = .02
        raw, decoded, _ = decoder.decode_sequence(list(probs), [.6]*7, [1.]*7)
        self.assertEqual((raw, decoded), ("888888A", "888888A"))


if __name__ == "__main__":
    unittest.main()
