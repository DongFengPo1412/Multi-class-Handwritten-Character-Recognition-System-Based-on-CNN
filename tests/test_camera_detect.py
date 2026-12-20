"""Exercise the legacy OpenCV loop without a camera, credentials or network."""
import unittest
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np
import torch

import camera_detect as camera


class CameraLoopTests(unittest.TestCase):
    def run_loop(self, keys, frames):
        cap = Mock()
        cap.read.side_effect = frames
        views = []
        future = Future()
        future.set_running_or_notify_cancel()  # Simulate a call already in flight.
        executor = Mock()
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
                            namedWindow=Mock(), resizeWindow=Mock(), imshow=Mock(),
                            waitKey=press, destroyAllWindows=Mock()), \
             patch.multiple(camera, scan_cameras=lambda: [0, 1], render_dashboard=render,
                            create_cloud_ocr=lambda: (Mock(), True, "enabled"),
                            ThreadPoolExecutor=Mock(return_value=executor), HandwrittenCNN=Mock(),
                            predict_with_tta=lambda *_: torch.ones(1, 62) / 62,
                            corrector=Mock(decode_sequence=Mock(return_value=("r", "r", "text")))), \
             patch.object(torch, "load", return_value={}):
            camera.main()
        return views, executor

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
