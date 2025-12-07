# pipelines/collubench_pipeline.py
"""
Phase 1B: Code Modality Pipeline for Collu-Bench.

This script:
- Loads the Collu-Bench dataset from Hugging Face.
- Cleans and validates token-level data.
- Normalizes log probabilities and pads to a fixed length.
- Embeds execution feedback using a sentence transformer.
- Saves the processed dataset to disk (Apache Arrow format).
"""

import os
# Disable TensorFlow in transformers (we only use PyTorch)
os.environ['USE_TF'] = '0'
os.environ['USE_TORCH'] = '1'

from typing import Dict, Any, List
import numpy as np
from datasets import load_dataset, Dataset, DatasetDict

from config import (
    COLLUBENCH_HF_NAME,
    COLLUBENCH_PROCESSED_DIR,
    MAX_SEQ_LEN,
    PAD_LOGPROB_VALUE,
)
from utils.logging_utils import get_logger
from utils.execution_embeddings import embed_execution_feedback

logger = get_logger(__name__)


def normalize_logprobs(logprobs: List[float]) -> np.ndarray:
    """
    Convert raw log-probabilities into standardized scores (Z-scores).
    Inputs: list of floats (log probs).
    Output: numpy array of same length.
    """
    arr = np.array(logprobs, dtype=np.float32)
    if len(arr) == 0:
        return arr
    mean = arr.mean()
    std = arr.std() if arr.std() > 1e-8 else 1.0
    z = (arr - mean) / std
    return z


def pad_or_truncate(sequence: np.ndarray, pad_value: float, max_len: int) -> np.ndarray:
    """
    Pads or truncates a 1D array to max_len.
    """
    if len(sequence) >= max_len:
        return sequence[:max_len]
    padded = np.full((max_len,), pad_value, dtype=sequence.dtype)
    padded[: len(sequence)] = sequence
    return padded


def process_collubench_split(split: str = "train") -> Dataset:
    """
    Process a single split (e.g., 'train', 'validation', 'test')
    of the Collu-Bench dataset.
    """
    logger.info(f"Loading Collu-Bench split: {split}")
    ds = load_dataset(COLLUBENCH_HF_NAME, split=split)

    # Check required columns (adjust names if Collu-Bench uses slightly different)
    required_cols = [
        "model_output",
        "token_logprobs",
        "hallucination_token_index",
        "execution",
    ]
    for col in required_cols:
        if col not in ds.column_names:
            raise ValueError(
                f"Expected column '{col}' in Collu-Bench, but not found. "
                f"Available: {ds.column_names}"
            )

    def _map_fn(example: Dict[str, Any]) -> Dict[str, Any]:
        code = example["model_output"]
        token_logprobs_raw = example["token_logprobs"]
        halluc_idx = example["hallucination_token_index"]
        exec_fb = example.get("execution", "")

        # Filter useless samples
        if token_logprobs_raw is None or len(token_logprobs_raw) == 0:
            return {
                "code": code,
                "ok_sample": False,
            }

        # Extract the top logprob from each token's list of candidates
        # Each element is a list of dicts: [{"decoded_token": ..., "logprob": ..., "token_id": ...}, ...]
        # We take the first one (highest probability)
        try:
            if isinstance(token_logprobs_raw[0], list):
                token_logprobs = [candidates[0]["logprob"] for candidates in token_logprobs_raw]
            else:
                # Fallback if it's already a list of floats
                token_logprobs = token_logprobs_raw
        except (KeyError, IndexError, TypeError) as e:
            return {
                "code": code,
                "ok_sample": False,
            }

        # Normalize logprobs
        z = normalize_logprobs(token_logprobs)
        z_padded = pad_or_truncate(z, PAD_LOGPROB_VALUE, MAX_SEQ_LEN)

        # Label: binary hallucination presence
        has_hallucination = (
            isinstance(halluc_idx, int) and 0 <= halluc_idx < len(token_logprobs)
        )

        # Localize hallucination (sequence labels)
        token_labels = np.zeros((len(token_logprobs),), dtype=np.int64)
        if has_hallucination:
            token_labels[halluc_idx:] = 1  # simple scheme: everything after index is 1
        token_labels_padded = pad_or_truncate(
            token_labels, pad_value=0, max_len=MAX_SEQ_LEN
        )

        # Execution feedback embedding
        exec_emb = embed_execution_feedback(exec_fb)

        return {
            "code": code,
            "logprob_features": z_padded,
            "token_labels": token_labels_padded,
            "has_hallucination": int(has_hallucination),
            "execution_embedding": exec_emb,
            "ok_sample": True,
        }

    logger.info("Processing Collu-Bench samples...")
    processed = ds.map(
        _map_fn,
        remove_columns=ds.column_names,
        desc=f"Processing Collu-Bench {split}",
    )

    # Filter out invalid samples
    processed = processed.filter(lambda ex: ex["ok_sample"] is True)
    return processed


def run_collubench_pipeline():
    """
    Entry point to run the full Collu-Bench feature extraction
    and save to disk.
    """
    logger.info("Starting Collu-Bench pipeline...")
    splits = ["train", "validation", "test"]
    processed_splits = {}

    for split in splits:
        try:
            processed_splits[split] = process_collubench_split(split)
        except Exception as e:
            logger.warning(f"Skipping split '{split}' due to error: {e}")

    ds_dict = DatasetDict(processed_splits)
    logger.info(f"Saving processed Collu-Bench dataset to {COLLUBENCH_PROCESSED_DIR}")
    ds_dict.save_to_disk(str(COLLUBENCH_PROCESSED_DIR))
    logger.info("Collu-Bench pipeline completed.")


if __name__ == "__main__":
    run_collubench_pipeline()
