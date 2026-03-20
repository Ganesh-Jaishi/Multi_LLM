"""
models/embeddings.py — Embedding model wrapper for RAG.
Uses sentence-transformers for local, offline embedding generation.
"""

import logging
import numpy as np
from config.config import EMBEDDING_MODEL

logger = logging.getLogger(__name__)

_model_cache: dict = {}


def get_embedding_model(model_name: str = EMBEDDING_MODEL):
    """
    Load (and cache) a SentenceTransformer embedding model.
    Returns the model instance.
    """
    global _model_cache
    if model_name not in _model_cache:
        try:
            from sentence_transformers import SentenceTransformer
            logger.info("Loading embedding model: %s", model_name)
            _model_cache[model_name] = SentenceTransformer(model_name)
        except ImportError:
            raise ImportError(
                "sentence-transformers not installed. Run: pip install sentence-transformers"
            )
        except Exception as e:
            logger.error("Failed to load embedding model: %s", e)
            raise
    return _model_cache[model_name]


def embed_texts(texts: list[str], model_name: str = EMBEDDING_MODEL) -> np.ndarray:
    """
    Embed a list of text strings.
    Returns a 2-D numpy array of shape (N, embedding_dim).
    """
    if not texts:
        return np.array([])
    try:
        model      = get_embedding_model(model_name)
        embeddings = model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
        return embeddings
    except Exception as e:
        logger.error("Embedding error: %s", e)
        raise


def embed_query(query: str, model_name: str = EMBEDDING_MODEL) -> np.ndarray:
    """
    Embed a single query string.
    Returns a 1-D numpy array.
    """
    try:
        result = embed_texts([query], model_name)
        return result[0]
    except Exception as e:
        logger.error("Query embedding error: %s", e)
        raise
