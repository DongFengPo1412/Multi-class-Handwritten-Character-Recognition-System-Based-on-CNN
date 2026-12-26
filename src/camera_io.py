"""Shared camera probing and recoverable OpenCV I/O for the two interfaces."""
from contextlib import suppress

import cv2
import numpy as np


_CAMERA_ERRORS = (cv2.error, OSError, RuntimeError)


def release_camera(capture):
    if capture is not None:
        with suppress(*_CAMERA_ERRORS):
            capture.release()


def open_camera(index, *, size=None):
    capture = None
    try:
        capture = cv2.VideoCapture(index)
        if capture.isOpened():
            if size is not None:
                capture.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
                capture.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
            return capture
    except _CAMERA_ERRORS:
        pass
    release_camera(capture)
    return None


def read_frame(capture):
    if capture is not None:
        try:
            ok, frame = capture.read()
        except _CAMERA_ERRORS:
            return None
        if (ok and isinstance(frame, np.ndarray) and frame.ndim == 3
                and frame.shape[2] == 3 and min(frame.shape[:2]) >= 2):
            return frame
    return None


def available_cameras(limit):
    indices = []
    for index in range(limit):
        capture = open_camera(index)
        try:
            if read_frame(capture) is not None:
                indices.append(index)
        finally:
            release_camera(capture)
    return indices
