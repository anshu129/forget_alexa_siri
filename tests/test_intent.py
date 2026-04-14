"""Tests for Zero-Shot Intent Classifier."""
import pytest
from unittest.mock import MagicMock, patch


class TestZeroShotIntentClassifier:

    @patch("core.intent.pipeline")
    def test_classify_returns_scores(self, mock_pipeline_fn):
        """Classifier should return scores for all labels."""
        mock_classifier = MagicMock()
        mock_classifier.return_value = {
            "labels": ["assistant command", "casual conversation", "background noise or unintelligible speech"],
            "scores": [0.92, 0.06, 0.02],
        }
        mock_pipeline_fn.return_value = mock_classifier

        from core.intent import ZeroShotIntentClassifier
        clf = ZeroShotIntentClassifier(model_name="facebook/bart-large-mnli")
        result = clf.classify("can you turn off the lights")

        assert "scores" in result
        assert "top_label" in result
        assert result["top_label"] == "assistant command"
        assert abs(result["top_score"] - 0.92) < 0.01

    @patch("core.intent.pipeline")
    def test_empty_text_returns_empty(self, mock_pipeline_fn):
        """Empty text should not call the model."""
        mock_pipeline_fn.return_value = MagicMock()
        from core.intent import ZeroShotIntentClassifier
        clf = ZeroShotIntentClassifier()
        result = clf.classify("")
        assert result["text"] == ""
        assert result["top_score"] == 0.0

    @patch("core.intent.pipeline")
    def test_all_labels_present(self, mock_pipeline_fn):
        mock_classifier = MagicMock()
        mock_classifier.return_value = {
            "labels": ["assistant command", "casual conversation", "background noise or unintelligible speech"],
            "scores": [0.1, 0.8, 0.1],
        }
        mock_pipeline_fn.return_value = mock_classifier
        from core.intent import ZeroShotIntentClassifier
        clf = ZeroShotIntentClassifier()
        result = clf.classify("the weather is really nice today")
        assert len(result["scores"]) == 3
        assert result["top_label"] == "casual conversation"
