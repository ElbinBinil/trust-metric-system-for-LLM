# pipelines/fusion_pipeline.py
"""
Phase 1E: Data Fusion and Serialization.

This script:
- Loads processed Collu-Bench code features.
- (Optionally) joins with ETF and API features if based on common IDs.
- Produces a unified dataset with:
    - logprob-based code tensors
    - execution embeddings
    - ETF metrics
    - API trust metrics
    - labels (has_hallucination, token_labels)
"""

from typing import Dict, Any
import numpy as np
from datasets import DatasetDict, load_from_disk, Dataset

from config import (
    COLLUBENCH_PROCESSED_DIR,
    ETF_PROCESSED_DIR,
    API_PROCESSED_DIR,
    FUSED_DATASET_DIR,
)
from utils.logging_utils import get_logger

logger = get_logger(__name__)


def fuse_collubench_with_aux(
    collubench_path: str,
    etf_path: str = None,
    api_path: str = None,
) -> DatasetDict:
    """
    Fuses Collu-Bench features with ETF and API features.

    For simplicity, we assume that:
    - All datasets have the same ordering and length per split.
    - This is true if they are generated from the same base dataset.
    In real-world scenarios, you may join by a sample_id instead.
    """
    logger.info(f"Loading Collu-Bench processed dataset from {collubench_path}")
    collu_ds: DatasetDict = load_from_disk(collubench_path)

    etf_ds = load_from_disk(etf_path) if etf_path else None
    api_ds = load_from_disk(api_path) if api_path else None

    fused_splits = {}

    for split in collu_ds.keys():
        logger.info(f"Fusing split: {split}")

        base = collu_ds[split]

        # Prepare auxiliary splits if they exist (matching split name)
        etf_split = etf_ds.get(split) if etf_ds else None
        api_split = api_ds.get(split) if api_ds else None

        def _map_fn(example: Dict[str, Any], idx: int) -> Dict[str, Any]:
            fused = dict(example)

            # Add ETF metrics if available
            if etf_split is not None:
                etf_row = etf_split[idx]
                fused["jaccard_similarity"] = etf_row.get("jaccard_similarity", 0.0)
                fused["unmapped_entity_ratio"] = etf_row.get(
                    "unmapped_entity_ratio", 0.0
                )

            # Add API features if available
            if api_split is not None:
                api_row = api_split[idx]
                fused["invalid_api_count"] = api_row.get("invalid_api_count", 0)
                fused["api_trust_score"] = api_row.get("api_trust_score", 1.0)

            # Ensure arrays are numpy (Arrow will handle them as list/array)
            fused["logprob_features"] = np.array(
                fused["logprob_features"], dtype=np.float32
            )
            fused["token_labels"] = np.array(
                fused["token_labels"], dtype=np.int64
            )
            fused["execution_embedding"] = np.array(
                fused["execution_embedding"], dtype=np.float32
            )

            return fused

        # map with 'with_indices=True' so we can use index to lookup ETF/API rows
        fused_split = base.map(
            lambda ex, idx: _map_fn(ex, idx),
            with_indices=True,
            desc=f"Fusing features for {split}",
        )
        fused_splits[split] = fused_split

    return DatasetDict(fused_splits)


def run_fusion_pipeline():
    """
    Entry point to run the final fusion and save unified dataset.
    """
    logger.info("Starting data fusion pipeline...")

    # TODO: replace with actual ETF/API paths that correspond to your base dataset
    etf_dataset_dir = None  # e.g. ETF_PROCESSED_DIR / "your-org_summary-code-dataset"
    api_dataset_dir = None  # e.g. API_PROCESSED_DIR / "lt-asset_collu-bench"

    fused = fuse_collubench_with_aux(
        collubench_path=str(COLLUBENCH_PROCESSED_DIR),
        etf_path=str(etf_dataset_dir) if etf_dataset_dir else None,
        api_path=str(api_dataset_dir) if api_dataset_dir else None,
    )

    logger.info(f"Saving fused dataset to {FUSED_DATASET_DIR}")
    fused.save_to_disk(str(FUSED_DATASET_DIR))
    logger.info("Data fusion complete. Phase 1 ready for Phase 2.")
    

if __name__ == "__main__":
    run_fusion_pipeline()
