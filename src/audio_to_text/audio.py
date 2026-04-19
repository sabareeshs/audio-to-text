from __future__ import annotations

import threading

import numpy as np

SAMPLE_RATE = 16_000


class AudioBuffer:
    def __init__(self, max_seconds: float) -> None:
        self._max_samples = int(max_seconds * SAMPLE_RATE)
        self._samples = np.zeros(0, dtype=np.float32)
        self._lock = threading.Lock()

    def extend(self, chunk: np.ndarray) -> None:
        mono = np.asarray(chunk, dtype=np.float32).reshape(-1)
        with self._lock:
            self._samples = np.concatenate((self._samples, mono))
            if self._samples.size > self._max_samples:
                self._samples = self._samples[-self._max_samples :]

    def snapshot(self) -> np.ndarray:
        with self._lock:
            return self._samples.copy()
