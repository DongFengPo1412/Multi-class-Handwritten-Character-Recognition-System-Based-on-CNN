"""Exercise desktop controls and the OpenCV loop without a camera or network."""
import tkinter as tk
import unittest
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np
import torch

import camera_detect as camera
from desktop_app import OCRDesktopApp


class DesktopShortcutTests(unittest.TestCase):
    def setUp(self):
        self.app = OCRDesktopApp.__new__(OCRDesktopApp)
        bindings = {}
        self.app.root = SimpleNamespace(bind=bindings.__setitem__)
        self.app.bind_keys()
        self.space = bindings["<space>"]
        self.app.frozen = self.app.baidu_enabled = False
        self.app.current_roi = np.zeros((20, 20), np.uint8)
        self.app.pending = None
        self.app.executor = Mock()
        self.app.add_log, self.app.status_badge = Mock(), Mock()
        self.app.recognize_button = Mock(spec=tk.Button)
        self.app.raw_card, self.app.corrected_card, self.app.baidu_card = Mock(), Mock(), Mock()

    def test_pending_and_failed_frame_cannot_show_previous_text(self):
        app = self.app
        app.root = Mock()
        app.render_preview = Mock()
        app.current_frame = None
        app.baidu_enabled = True
        app.executor.submit.side_effect = lambda *args: Future()
        cards = (app.raw_card, app.corrected_card, app.baidu_card)
        app.start_recognition()
        local = SimpleNamespace(raw_text="A", corrected_text="A", contexts=[], character_count=1,
                                line_count=1, threshold=app.current_roi, boxes=[], uncertain=[])
        app.pending.set_result((local, SimpleNamespace(text="A", average_confidence=None), ""))
        app.poll_result()
        app.unfreeze()
        for card in cards:
            self.assertEqual(card.set_result.call_args.args[0], "A")

        app.current_roi = np.full((20, 20), 255, np.uint8)
        app.start_recognition()
        for card in cards:
            card.set_result.assert_called_with("--", "正在识别当前帧")
        app.pending.set_exception(RuntimeError("local failure"))
        app.poll_result()
        self.assertFalse(app.frozen)
        for card in cards:
            card.set_result.assert_called_with("--", "本帧识别失败")

    def test_cancel_and_submission_failure_clear_pending_state(self):
        app = self.app
        app.executor.submit.return_value = Future()
        app.start_recognition()
        app.unfreeze()
        cards = (app.raw_card, app.corrected_card, app.baidu_card)
        for card in cards:
            card.set_result.assert_called_with("--", "已取消本帧识别")
        app.current_roi = np.zeros((20, 20), np.uint8)
        app.executor.submit.side_effect = RuntimeError("worker unavailable")
        app.start_recognition()
        self.assertFalse(app.frozen)
        self.assertIsNone(app.pending)
        for card in cards:
            card.set_result.assert_called_with("--", "本帧识别失败")

    def test_quick_resume_blocks_resubmission_until_camera_supplies_new_pixels(self):
        app = self.app
        app.root, app.capture, app.video_label = Mock(), Mock(), Mock()
        app.video_label.winfo_width.return_value = 700
        app.video_label.winfo_height.return_value = 500
        app.render_preview = Mock()
        app.camera_unavailable = app.closed = False
        app.baidu_client, app.baidu_button, app.baidu_badge = Mock(), Mock(), Mock()
        app.executor.submit.side_effect = lambda *args: Future()
        app.start_recognition()
        old = app.pending
        app.unfreeze()
        app.toggle_baidu()
        self.space(SimpleNamespace(widget=Mock(spec=tk.Label)))
        self.assertTrue(old.cancelled())
        self.assertFalse(app.frozen)
        self.assertIsNone(app.pending)
        app.executor.submit.assert_called_once()
        app.capture.read.assert_not_called()

        frame = np.full((100, 100, 3), 170, np.uint8)
        app.capture.read.return_value = (True, frame)
        with patch("desktop_app.cv_to_photo"):
            app.update_camera()
        app.start_recognition()
        self.assertTrue(app.frozen)
        self.assertEqual(app.executor.submit.call_count, 2)
        np.testing.assert_array_equal(app.executor.submit.call_args.args[1], frame[19:81, 19:81])
        self.assertFalse(app.cloud_cancel.is_set())

    def test_space_on_button_only_invokes_the_button_command(self):
        # Tk invokes the focused button after the window's Space binding returns.
        self.space(SimpleNamespace(widget=Mock(spec=tk.Button)))  # e.g. Switch Camera
        self.space(SimpleNamespace(widget=self.app.recognize_button))
        self.app.executor.submit.assert_not_called()
        self.app.start_recognition()  # delayed Recognize button command
        self.app.executor.submit.assert_called_once()
        self.assertTrue(self.app.frozen)
        self.assertIs(self.app.pending, self.app.executor.submit.return_value)

    def test_space_outside_buttons_recognizes_and_resumes(self):
        event = SimpleNamespace(widget=Mock(spec=tk.Label))
        self.space(event)
        self.app.executor.submit.assert_called_once()
        self.assertTrue(self.app.frozen)
        self.space(event)
        self.assertFalse(self.app.frozen)
        self.assertIsNone(self.app.pending)
        self.app.executor.submit.return_value.cancel.assert_called_once()


class CameraLoopTests(unittest.TestCase):
    def run_loop(self, keys, frames):
        cap = self.capture = Mock()
        cap.read.side_effect = frames
        self.close_windows = Mock()
        self.shown = []
        self.closed = []
        views = []
        future = Future()
        future.set_running_or_notify_cancel()  # Simulate a call already in flight.
        executor = self.pool = Mock()
        executor.submit.return_value = future

        def render(**view):
            views.append(view)
            return view["frame"]

        def press(delay):
            key = next(keys)
            if key in "bc" and executor.submit.called:
                future.set_result((SimpleNamespace(text="stale", lines=[], average_confidence=1), None))
            return ord(key)

        with patch.multiple(camera.cv2, VideoCapture=Mock(return_value=cap),
                            namedWindow=Mock(), resizeWindow=Mock(),
                            imshow=lambda name, image: self.shown.append((name, cap.read.call_count)),
                            destroyWindow=self.closed.append, waitKey=press,
                            destroyAllWindows=self.close_windows), \
             patch.multiple(camera, scan_cameras=lambda: [0, 1], render_dashboard=render,
                            create_cloud_ocr=lambda: (Mock(), True, "enabled"),
                            ThreadPoolExecutor=Mock(return_value=executor), HandwrittenCNN=Mock(),
                            predict_with_tta=lambda *_: torch.ones(1, 62) / 62,
                            corrector=Mock(decode_sequence=Mock(return_value=("r", "r", "text")))), \
             patch.object(camera, "load_weights"):
            camera.main()
        return views, executor

    def test_both_scanners_skip_open_or_read_errors_and_release_each_handle(self):
        frame = np.zeros((32, 32, 3), np.uint8)
        for scan in (OCRDesktopApp.scan_cameras, camera.scan_cameras):
            with self.subTest(scan=scan):
                failed, valid, closed = Mock(), Mock(), Mock()
                failed.read.side_effect = cv2.error("disconnected")
                valid.read.return_value = True, frame
                closed.isOpened.return_value = False
                with patch.object(cv2, "VideoCapture",
                                  side_effect=[failed, valid, closed, OSError("busy")]):
                    self.assertEqual(scan(4), [1])
                for cap in (failed, valid, closed):
                    cap.release.assert_called_once()

    def test_unavailable_camera_and_setup_failure_leave_a_retry_path(self):
        with patch.object(cv2, "VideoCapture", side_effect=RuntimeError("busy")):
            self.assertEqual(OCRDesktopApp.scan_cameras(), [0])
            self.assertEqual(camera.scan_cameras(), [])
            self.assertIsNone(OCRDesktopApp.open_camera(0))
        cap = Mock()
        cap.set.side_effect = cv2.error("setup failed")
        with patch.object(cv2, "VideoCapture", return_value=cap):
            self.assertIsNone(OCRDesktopApp.open_camera(0))
        cap.release.assert_called_once()

    def test_read_error_allows_retry_then_quit(self):
        views, executor = self.run_loop(iter("xq"), [
            cv2.error("unplugged"), (True, np.zeros((128, 128, 3), np.uint8)),
        ])
        self.assertEqual(len(views), 1)
        self.assertEqual(self.capture.release.call_count, 2)
        self.close_windows.assert_called_once()
        executor.shutdown.assert_called_once_with(wait=False, cancel_futures=True)

    def test_unexpected_failure_also_releases_resources(self):
        with self.assertRaisesRegex(ValueError, "unexpected"):
            self.run_loop(iter(""), [ValueError("unexpected")])
        self.capture.release.assert_called_once()
        self.pool.shutdown.assert_called_once_with(wait=False, cancel_futures=True)
        self.close_windows.assert_called_once()

    def test_empty_recognition_clears_previous_debug_segments(self):
        blank = np.full((240, 320, 3), 255, np.uint8)
        text = blank.copy()
        cv2.putText(text, "r", (80, 100), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 4)
        self.run_loop(iter("d  q"), [(True, text)] * 2 + [(True, blank)] * 2)
        self.assertIn(("Debug: Segments", 2), self.shown)
        self.assertIn("Debug: Segments", self.closed)
        self.assertNotIn("AI Vision Debug", self.closed)
        self.assertNotIn(("Debug: Segments", 4), self.shown)

    def test_switch_and_disable_discard_late_cloud_result(self):
        frame = np.full((240, 320, 3), 255, np.uint8)
        cv2.putText(frame, "r", (80, 100), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 4)
        for key in ("b", "c"):
            with self.subTest(key=key):
                views, executor = self.run_loop(iter(" " + key + "q"), [(True, frame)] * 3)
                executor.submit.assert_called_once()
                self.assertEqual(views[-1]["roi_rect"], (40, 0, 280, 240))
                self.assertEqual(views[-1]["cloud_result"], "")
                self.assertEqual(views[-1]["cloud_enabled"], key != "b")
                self.assertEqual(views[-1]["current_cam"], int(key == "c"))

    def test_disconnect_handles_camera_change_and_quit(self):
        large = np.zeros((480, 640, 3), np.uint8)
        views, _ = self.run_loop(iter("cdq"), [(False, None), (True, large), (False, None)])
        self.assertEqual(views[0]["current_cam"], 1)
        self.assertEqual(views[0]["roi_rect"], (145, 65, 495, 415))
