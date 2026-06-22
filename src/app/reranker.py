import logging
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

logger = logging.getLogger(__name__)


def _find_model_path() -> Path:
    env_path = os.environ.get("RERANKER_MODEL_PATH")
    if env_path:
        return Path(env_path)
    current = Path(__file__).resolve().parent
    for _ in range(10):
        candidate = current / "bge-reranker-large"
        if candidate.is_dir():
            return candidate
        current = current.parent
    raise FileNotFoundError("Could not find bge-reranker-large")


MODEL_DIR = _find_model_path()
ONNX_PATH = MODEL_DIR / "onnx" / "model.onnx"

_session: ort.InferenceSession | None = None
_tokenizer: AutoTokenizer | None = None


def _get_session() -> ort.InferenceSession:
    global _session
    if _session is None:
        logger.info("Loading ONNX model from %s", ONNX_PATH)
        _session = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
        logger.info("ONNX model loaded")
    return _session


def _get_tokenizer() -> AutoTokenizer:
    global _tokenizer
    if _tokenizer is None:
        logger.info("Loading tokenizer from %s", MODEL_DIR)
        _tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
        logger.info("Tokenizer loaded")
    return _tokenizer


def rerank(query: str, documents: list[str], top_n: int | None = None) -> list[dict]:
    tokenizer = _get_tokenizer()
    session = _get_session()

    pairs = [(query, doc) for doc in documents]
    encoded = tokenizer(
        pairs,
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors="np",
    )

    inputs = {
        "input_ids": encoded["input_ids"].astype(np.int64),
        "attention_mask": encoded["attention_mask"].astype(np.int64),
    }

    logits = session.run(None, inputs)[0]
    scores = 1.0 / (1.0 + np.exp(-logits.squeeze(-1)))

    indexed = [(int(i), float(scores[i])) for i in range(len(documents))]
    indexed.sort(key=lambda x: x[1], reverse=True)

    if top_n is not None:
        indexed = indexed[:top_n]

    return [{"index": idx, "relevance_score": score} for idx, score in indexed]
