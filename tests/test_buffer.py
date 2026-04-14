"""Tests for RollingAudioBuffer."""
import numpy as np
import time
import pytest
from core.buffer import RollingAudioBuffer


class TestRollingAudioBuffer:

    def test_add_and_get(self):
        buf = RollingAudioBuffer(window_seconds=2, sample_rate=16000)
        chunk = np.ones(512, dtype=np.float32)
        buf.add_chunk(chunk)
        audio = buf.get_audio()
        assert len(audio) == 512
        assert np.allclose(audio, 1.0)

    def test_rolling_window_truncates(self):
        """Buffer should not exceed max_samples."""
        buf = RollingAudioBuffer(window_seconds=1, sample_rate=16000)
        max_samples = 16000
        # Add 2 seconds worth of audio (should truncate to 1s)
        for _ in range(64):
            chunk = np.ones(512, dtype=np.float32)
            buf.add_chunk(chunk)
        audio = buf.get_audio()
        assert len(audio) <= max_samples

    def test_clear_resets_buffer(self):
        buf = RollingAudioBuffer(window_seconds=2, sample_rate=16000)
        buf.add_chunk(np.ones(512, dtype=np.float32))
        buf.clear()
        assert not buf.has_audio()
        audio = buf.get_audio()
        assert len(audio) == 0

    def test_should_flush_after_silence(self):
        buf = RollingAudioBuffer(
            window_seconds=2,
            sample_rate=16000,
            max_silence_before_flush=0.1,  # 100ms for testing
        )
        buf.add_chunk(np.zeros(512, dtype=np.float32), is_speech=True)
        assert not buf.should_flush()
        time.sleep(0.15)
        assert buf.should_flush()

    def test_duration_seconds(self):
        buf = RollingAudioBuffer(window_seconds=5, sample_rate=16000)
        buf.add_chunk(np.zeros(16000, dtype=np.float32))  # 1 second
        assert abs(buf.duration_seconds() - 1.0) < 0.01
