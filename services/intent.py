import logging
from pathlib import Path
from typing import Dict, Optional

from transformers import pipeline

logger = logging.getLogger(__name__)


class IntentClassificationService:
    def __init__(self, model_dir: Path, threshold: float = 0.4):
        self.model_dir = Path(model_dir)
        self.threshold = threshold
        self.pipeline = self._load_pipeline()

    def _load_pipeline(self):
        if not self.model_dir.exists():
            logger.warning("Intent model directory not found: %s. Using zero-shot classifier.", self.model_dir)
            # Use zero-shot classification as fallback
            candidate_labels = [
                "order_status", "order_cancellation", "refund_request", "subscription_issue",
                "technical_support", "payment_issue", "shipping_question", "product_return",
                "account_update", "general_inquiry"
            ]
            return pipeline(
                "zero-shot-classification",
                model="facebook/bart-large-mnli",
                return_all_scores=True,
            ), candidate_labels
        else:
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
            logger.info("Loading intent classifier from %s", self.model_dir)
            tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
            model = AutoModelForSequenceClassification.from_pretrained(self.model_dir)
            return pipeline(
                "text-classification",
                model=model,
                tokenizer=tokenizer,
                return_all_scores=True,
            ), None

    def classify(self, text: str) -> Dict[str, Optional[object]]:
        text = text.strip()
        if not text:
            return {"intent": "unknown", "confidence": 0.0, "scores": []}

        logger.info("Classifying intent for text: %s", text)
        if isinstance(self.pipeline, tuple):
            # Zero-shot
            pipe, candidate_labels = self.pipeline
            result = pipe(text, candidate_labels)
            scores = result["scores"]
            labels = result["labels"]
            sorted_scores = sorted(zip(labels, scores), key=lambda x: x[1], reverse=True)
            best_label, best_score = sorted_scores[0]
            intent = best_label if best_score > self.threshold else "uncertain"
            return {
                "intent": intent,
                "confidence": float(best_score),
                "scores": [{"label": l, "score": s} for l, s in sorted_scores],
            }
        else:
            # Fine-tuned
            scores = self.pipeline(text)[0]
            sorted_scores = sorted(scores, key=lambda item: item["score"], reverse=True)
            best = sorted_scores[0]
            intent = best["label"]
            confidence = float(best["score"])
            if confidence < self.threshold:
                intent = "uncertain"

            return {
                "intent": intent,
                "confidence": confidence,
                "scores": sorted_scores,
            }
