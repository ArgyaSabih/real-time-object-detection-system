from __future__ import annotations

import sys
import time
from typing import Optional, Tuple

import cv2
import numpy as np

import config


class CameraError(RuntimeError):
    pass


def _preferred_backend() -> int:
    if sys.platform.startswith("win"):
        return cv2.CAP_DSHOW
    if sys.platform.startswith("linux"):
        return cv2.CAP_V4L2
    if sys.platform == "darwin":
        return cv2.CAP_AVFOUNDATION
    return cv2.CAP_ANY


class Camera:
    def __init__(
        self,
        index: int = config.CAMERA_INDEX,
        width: int = config.FRAME_WIDTH,
        height: int = config.FRAME_HEIGHT,
        fps: int = config.CAMERA_FPS,
    ) -> None:
        self.index = index
        self.width = width
        self.height = height
        self.fps = fps

        self._capture: Optional[cv2.VideoCapture] = None
        self._consecutive_failures = 0

    def open(self) -> "Camera":
        capture = cv2.VideoCapture(self.index, _preferred_backend())

        if not capture.isOpened():
            capture.release()
            raise CameraError(
                f"Perangkat kamera pada indeks {self.index} tidak dapat diakses.\n"
                "Kemungkinan penyebab:\n"
                "  - Kamera sedang digunakan aplikasi lain "
                "(Zoom, Teams, Google Meet, atau peramban).\n"
                "  - Izin akses kamera belum diberikan oleh sistem operasi.\n"
                "  - Indeks kamera tidak sesuai; ubah CAMERA_INDEX pada config.py "
                "(coba nilai 1 atau 2 untuk webcam eksternal)."
            )

        capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        capture.set(cv2.CAP_PROP_FPS, self.fps)
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self._capture = capture
        self._consecutive_failures = 0

        if not self._warm_up():
            self.release()
            raise CameraError(
                f"Kamera pada indeks {self.index} terbuka namun tidak menghasilkan "
                "bingkai yang valid. Periksa apakah penutup privasi kamera masih "
                "tertutup atau driver kamera bermasalah."
            )

        return self

    def _warm_up(self) -> bool:
        deadline = time.perf_counter() + config.CAMERA_WARMUP_SECONDS

        while time.perf_counter() < deadline:
            success, frame = self._capture.read()
            if success and frame is not None and frame.size > 0:
                return True

        return False

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        if self._capture is None:
            raise CameraError("Camera.read() dipanggil sebelum Camera.open().")

        success, frame = self._capture.read()

        if not success or frame is None or frame.size == 0:
            self._consecutive_failures += 1
            if self._consecutive_failures >= config.MAX_CONSECUTIVE_READ_FAILURES:
                raise CameraError(
                    f"Pembacaan bingkai gagal sebanyak {self._consecutive_failures} "
                    "kali berturut-turut. Perangkat kamera diasumsikan terputus."
                )
            return False, None

        self._consecutive_failures = 0
        return True, frame

    def release(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None


    @property
    def is_open(self) -> bool:
        return self._capture is not None and self._capture.isOpened()

    @property
    def actual_resolution(self) -> Tuple[int, int]:
        if self._capture is None:
            return (0, 0)

        width = int(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return (width, height)

    def __enter__(self) -> "Camera":
        return self.open()

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.release()
