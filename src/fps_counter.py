from __future__ import annotations

import time
from collections import deque

import config


class FPSCounter:

    def __init__(self, window: int = config.FPS_AVERAGE_WINDOW) -> None:
        if window < 1:
            raise ValueError("window harus bernilai sekurang-kurangnya 1")

        self._window = window
        self._intervals: deque[float] = deque(maxlen=window)
        self._last_timestamp: float | None = None

    def update(self) -> float:
        now = time.perf_counter()

        if self._last_timestamp is not None:
            interval = now - self._last_timestamp
            if interval > 0:
                self._intervals.append(interval)

        self._last_timestamp = now
        return self.value()

    def value(self) -> float:
        if not self._intervals:
            return 0.0

        mean_interval = sum(self._intervals) / len(self._intervals)
        if mean_interval <= 0:
            return 0.0

        return 1.0 / mean_interval

    def reset(self) -> None:
        self._intervals.clear()
        self._last_timestamp = None
