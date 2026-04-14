"""
core/intent.py
Zero-Shot Intent Classification using HuggingFace NLI models.

Core innovation: No training data required.
Uses Natural Language Inference (NLI) to detect assistant intent.
"""

import logging
import time
from typing import Optional
from transformers import pipeline

logger = logging.getLogger(__name__)


class ZeroShotIntentClassifier:
    """
    Classifies text into intent categories without any training labels.

    Uses zero-shot NLI (Natural Language Inference) whereby a hypothesis
    "This text is an [label]" is tested against the input text.

    Example:
        Input:  "can you turn off the lights"
        Output: {
            "assistant command": 0.92,
            "casual conversation": 0.06,
            "background noise or unintelligible speech": 0.02
        }
    """

    def __init__(
        self,
        model_name: str = "facebook/bart-large-mnli",
        candidate_labels: Optional[list] = None,
        multi_label: bool = False,
    ):
        self.model_name = model_name
        self.candidate_labels = candidate_labels or [
            "assistant command",
            "casual conversation",
            "background noise or unintelligible speech",
        ]
        self.multi_label = multi_label
        self.classifier = None
        self._load_model()

    def _load_model(self):
        """Load the zero-shot classification pipeline."""
        logger.info(f"Loading zero-shot classifier: {self.model_name}")
        start = time.time()
        try:
            self.classifier = pipeline(
                "zero-shot-classification",
                model=self.model_name,
                device=-1,  # CPU; set to 0 for GPU
            )
            elapsed = time.time() - start
            logger.info(f"Intent classifier loaded in {elapsed:.2f}s")
        except Exception as e:
            logger.error(f"Failed to load intent classifier: {e}")
            raise

    def classify(self, text: str) -> dict:
        """
        Classify text and return intent scores.

        Args:
            text: Transcribed speech text

        Returns:
            dict with keys:
                - labels (list[str]): labels sorted by score
                - scores (dict[str, float]): label → probability
                - top_label (str): highest scoring label
                - top_score (float): highest score
                - duration_ms (float): inference time
        """
        if not text or not text.strip():
            return self._empty_result()

        start = time.time()
        try:
            result = self.classifier(
                text,
                candidate_labels=self.candidate_labels,
                multi_label=self.multi_label,
            )
            elapsed_ms = (time.time() - start) * 1000

            scores = dict(zip(result["labels"], result["scores"]))
            top_label = result["labels"][0]
            top_score = result["scores"][0]

            logger.debug(
                f"Intent [{elapsed_ms:.0f}ms]: '{top_label}' ({top_score:.2f}) | text='{text[:60]}'"
            )

            return {
                "labels": result["labels"],
                "scores": scores,
                "top_label": top_label,
                "top_score": top_score,
                "duration_ms": elapsed_ms,
                "text": text,
            }
        except Exception as e:
            logger.error(f"Intent classification failed: {e}")
            return self._empty_result()

    def _empty_result(self) -> dict:
        return {
            "labels": self.candidate_labels,
            "scores": {label: 0.0 for label in self.candidate_labels},
            "top_label": self.candidate_labels[-1],
            "top_score": 0.0,
            "duration_ms": 0.0,
            "text": "",
        }
