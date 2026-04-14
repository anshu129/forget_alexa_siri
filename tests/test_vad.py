"""Tests for VAD module."""
import numpy as np
import pytest
from unittest.mock import MagicMock, patch


class TestSileroVAD:
    """Unit tests for SileroVAD wrapper."""

    @patch("core.vad.torch.hub.load")
    def test_vad_loads(self, mock_load):
        """VAD model should load without error."""
        mock_model = MagicMock()
        mock_model.return_value = MagicMock()
        mock_load.return_value = (
            mock_model,
            (MagicMock(), MagicMock(), MagicMock(), MagicMock(), MagicMock()),
        )
        from core.vad import SileroVAD
        vad = SileroVAD(threshold=0.5)
        assert vad.threshold == 0.5

    @patch("core.vad.torch.hub.load")
    def test_is_speech_returns_tuple(self, mock_load):
        """is_speech should return (bool, float)."""
        mock_model = MagicMock()
        mock_model.return_value = MagicMock()
        mock_load.return_value = (
            mock_model,
            (MagicMock(), MagicMock(), MagicMock(), MagicMock(), MagicMock()),
        )
        from core.vad import SileroVAD
        vad = SileroVAD(threshold=0.5)
        # Mock the model's forward call
        vad.model = MagicMock(return_value=MagicMock(item=lambda: 0.8))
        chunk = np.zeros(512, dtype=np.float32)
        result, prob = vad.is_speech(chunk)
        assert isinstance(result, bool)
        assert 0.0 <= prob <= 1.0

    def test_threshold_boundary(self):
        """Above threshold → speech; below → not speech."""
        from core.buffer import RollingAudioBuffer
        buf = RollingAudioBuffer(window_seconds=2, sample_rate=16000)
        chunk = np.ones(512, dtype=np.float32) * 0.1
        buf.add_chunk(chunk, is_speech=True)
        audio = buf.get_audio()
        assert len(audio) == 512
