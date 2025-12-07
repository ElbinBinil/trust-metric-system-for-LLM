# utils/execution_embeddings.py
"""
Utilities to convert execution feedback strings (errors, logs)
into dense vector embeddings using a sentence transformer.
"""

import os
# Disable TensorFlow in transformers (we only use PyTorch)
os.environ['USE_TF'] = '0'
os.environ['USE_TORCH'] = '1'

from typing import List
import numpy as np
from sentence_transformers import SentenceTransformer

from config import EXEC_EMBEDDING_MODEL_NAME, EXEC_EMBEDDING_DIM

_model = None


def get_execution_embedding_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(EXEC_EMBEDDING_MODEL_NAME)
    return _model


def embed_execution_feedback(feedback: str) -> np.ndarray:
    """
    Returns a 1D numpy array of shape (EXEC_EMBEDDING_DIM,)
    for the given execution feedback string.
    """
    model = get_execution_embedding_model()
    if not feedback:
        return np.zeros(EXEC_EMBEDDING_DIM, dtype=np.float32)
    emb = model.encode(feedback, convert_to_numpy=True)
    return emb.astype(np.float32)


def batch_embed_execution_feedback(feedback_list: List[str]) -> np.ndarray:
    """
    Batch version for efficiency. Returns array (N, EXEC_EMBEDDING_DIM).
    """
    model = get_execution_embedding_model()
    if not feedback_list:
        return np.zeros((0, EXEC_EMBEDDING_DIM), dtype=np.float32)
    embs = model.encode(feedback_list, convert_to_numpy=True)
    return embs.astype(np.float32)
