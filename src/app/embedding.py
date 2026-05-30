import logging
from functools import lru_cache

from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

from pathlib import Path

def _find_model_path() -> str:
    current = Path(__file__).resolve().parent
    for _ in range(10):
        candidate = current / "bge-large-zh-v1.5"
        if candidate.is_dir():
            return str(candidate)
        current = current.parent
    raise FileNotFoundError("Could not find bge-large-zh-v1.5")

MODEL_PATH = _find_model_path()


@lru_cache(maxsize=1)
def get_model() -> SentenceTransformer:
    logger.info("Loading model from %s", MODEL_PATH)
    model = SentenceTransformer(MODEL_PATH)
    logger.info("Model loaded")
    return model


def encode(texts: list[str]) -> list[list[float]]:
    model = get_model()
    embeddings = model.encode(texts, normalize_embeddings=True)
    return embeddings.tolist()
