"""
core/stt.py
Speech-to-Text using OpenAI Whisper.
"""

import numpy as np
import whisper
import logging
import time
from typing import Optional

logger = logging.getLogger(__name__)


class WhisperSTT:
    """
    Wrapper around OpenAI Whisper for offline speech transcription.

    Supports: tiny, base, small, medium, large
    Recommended: 'base' for the best speed/accuracy tradeoff on CPU.
    """

    def __init__(self, model_name: str = "base", language: Optional[str] = None, fp16: bool = False):
        self.model_name = model_name
        self.language = language
        self.fp16 = fp16
        self.model = None
        self._load_model()

    def _load_model(self):
        """Load the Whisper model."""
        logger.info(f"Loading Whisper '{self.model_name}' model...")
        start = time.time()
        self.model = whisper.load_model(self.model_name)
        elapsed = time.time() - start
        logger.info(f"Whisper loaded in {elapsed:.2f}s")

    def transcribe(self, audio: np.ndarray) -> dict:
        """
        Transcribe audio to text.

        Args:
            audio: float32 numpy array, mono, 16kHz

        Returns:
            dict with keys:
                - text (str): transcribed text
                - language (str): detected language
                - duration_ms (float): processing time
                - segments (list): word-level segments
        """
        if audio is None or len(audio) == 0:
            return {"text": "", "language": "unknown", "duration_ms": 0.0, "segments": []}

        # Whisper expects float32 in [-1, 1]
        audio = audio.astype(np.float32)
        audio_abs_max = np.abs(audio).max()
        if audio_abs_max > 1.0:
            audio = audio / (audio_abs_max + 1e-8)

        options = {
            "fp16": self.fp16,
            "language": self.language,
        }

        start = time.time()
        try:
            result = self.model.transcribe(audio, **options)
            elapsed_ms = (time.time() - start) * 1000
            text = result.get("text", "").strip()
            logger.debug(f"STT [{elapsed_ms:.0f}ms]: '{text}'")
            return {
                "text": text,
                "language": result.get("language", "unknown"),
                "duration_ms": elapsed_ms,
                "segments": result.get("segments", []),
            }
        except Exception as e:
            logger.error(f"Whisper transcription failed: {e}")
            return {"text": "", "language": "unknown", "duration_ms": 0.0, "segments": []}
