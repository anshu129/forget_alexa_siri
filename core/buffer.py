"""
core/buffer.py
Thread-safe rolling audio buffer (circular window).
"""

import numpy as np
import threading
import time
import logging
from collections import deque
from typing import Optional

logger = logging.getLogger(__name__)


class RollingAudioBuffer:
    """
    A thread-safe circular audio buffer that maintains the last N seconds
    of audio. This captures context *before* a trigger event.

    Example: "can you turn off the lights"
    Without buffer → only "lights" captured after VAD fires
    With buffer    → full sentence captured
    """

    def __init__(
        self,
        window_seconds: float = 8.0,
        sample_rate: int = 16000,
        max_silence_before_flush: float = 3.0,
    ):
        self.window_seconds = window_seconds
        self.sample_rate = sample_rate
        self.max_silence_before_flush = max_silence_before_flush

        # Max total samples in buffer
        self._max_samples = int(window_seconds * sample_rate)
        self._buffer: deque[float] = deque(maxlen=self._max_samples)
        self._lock = threading.Lock()
        self._last_speech_time: Optional[float] = None

    def add_chunk(self, chunk: np.ndarray, is_speech: bool = True):
        """
        Append an audio chunk to the rolling buffer.

        Args:
            chunk: float32 numpy array (mono)
            is_speech: Whether VAD flagged this chunk as speech
        """
        with self._lock:
            self._buffer.extend(chunk.tolist())
            if is_speech:
                self._last_speech_time = time.time()

    def get_audio(self) -> np.ndarray:
        """
        Retrieve the entire current buffer as a numpy array.

        Returns:
            float32 numpy array of all buffered audio
        """
        with self._lock:
            return np.array(list(self._buffer), dtype=np.float32)

    def clear(self):
        """Clear the buffer (call after a successful trigger fires)."""
        with self._lock:
            self._buffer.clear()
            self._last_speech_time = None

    def should_flush(self) -> bool:
        """
        Returns True if enough silence has passed that we should
        flush the buffer and attempt transcription + intent check.
        """
        if self._last_speech_time is None:
            return False
        return (time.time() - self._last_speech_time) >= self.max_silence_before_flush

    def has_audio(self) -> bool:
        """Returns True if the buffer contains any samples."""
        return len(self._buffer) > 0

    def duration_seconds(self) -> float:
        """Returns the current duration of audio in the buffer."""
        return len(self._buffer) / self.sample_rate

    @property
    def last_speech_time(self) -> Optional[float]:
        return self._last_speech_time
