import os
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
import torch

LOCAL_MODEL_PATH = os.environ.get("LOCAL_MODEL_PATH", "models/my_local_model")
MODEL_NAME = os.environ.get("MODEL_NAME", "distilbert-base-uncased-finetuned-sst-2-english")


def _choose_model_path():
    # Prefer local path if it exists
    if os.path.isdir(LOCAL_MODEL_PATH) and os.listdir(LOCAL_MODEL_PATH):
        return LOCAL_MODEL_PATH
    return MODEL_NAME


class SentimentModel:
    """Wrapper that loads the tokenizer and model once and exposes a predict() method."""

    def __init__(self):
        self.device = 0 if torch.cuda.is_available() else -1
        self.model_source = _choose_model_path()

        # Load tokenizer & model (will download if model_source is a hub id)
        print(f"Loading model from: {self.model_source} (device={'cuda' if self.device==0 else 'cpu'})")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_source)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_source)

        # Build pipeline (pipeline handles batching, tokenization, softmax -> label mapping)
        self.pipeline = pipeline(
            task="sentiment-analysis",
            model=self.model,
            tokenizer=self.tokenizer,
            device=self.device,  # -1 = CPU, 0+ = GPU id
        )

    def predict(self, texts):
        """Accepts a single string or a list of strings. Returns pipeline output (list of dicts).

        Example output for one input: [{'label': 'POSITIVE', 'score': 0.9998}]
        """
        if isinstance(texts, str):
            texts = [texts]
        return self.pipeline(texts)


# If you want a module-level singleton
_model_singleton = None


def get_model():
    global _model_singleton
    if _model_singleton is None:
        _model_singleton = SentimentModel()
    return _model_singleton