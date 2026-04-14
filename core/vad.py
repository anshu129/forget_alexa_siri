"""
core/vad.py
Voice Activity Detection using Silero VAD
"""

import numpy as np
import torch
import logging
from typing import Optional

logger = logging.getLogger(__name__)


class SileroVAD:
    """
    Wrapper around Silero VAD model.
    Detects the presence of speech in audio chunks.
    """

    def __init__(self, threshold: float = 0.5, sample_rate: int = 16000):
        self.threshold = threshold
        self.sample_rate = sample_rate
        self.model = None
        self._load_model()

    def _load_model(self):
        """Load Silero VAD from torch hub."""
        logger.info("Loading Silero VAD model...")
        try:
            model, utils = torch.hub.load(
                repo_or_dir="snakers4/silero-vad",
                model="silero_vad",
                force_reload=False,
                onnx=False,
            )
            self.model = model
            (
                self.get_speech_timestamps,
                self.save_audio,
                self.read_audio,
                self.VADIterator,
                self.collect_chunks,
            ) = utils
            self.model.eval()
            logger.info("Silero VAD loaded successfully.")
        except Exception as e:
            logger.error(f"Failed to load Silero VAD: {e}")
            raise

    def is_speech(self, audio_chunk: np.ndarray) -> tuple[bool, float]:
        """
        Check if an audio chunk contains speech.

        Args:
            audio_chunk: numpy array of float32 audio samples (mono, 16kHz)

        Returns:
            (is_speech: bool, probability: float)
        """
        try:
            tensor = torch.from_numpy(audio_chunk).float()
            # Silero expects values in [-1, 1]
            if tensor.abs().max() > 1.0:
                tensor = tensor / (tensor.abs().max() + 1e-8)

            with torch.no_grad():
                prob = self.model(tensor, self.sample_rate).item()

            return prob >= self.threshold, prob
        except Exception as e:
            logger.warning(f"VAD inference error: {e}")
            return False, 0.0

    def reset_states(self):
        """Reset VAD internal state (call between sessions)."""
        if self.model:
            self.model.reset_states()
