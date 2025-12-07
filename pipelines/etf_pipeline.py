# pipelines/etf_pipeline.py
"""
Phase 1C: Summary Modality Pipeline (Entity Tracing Framework).

This script:
- Parses code with AST to extract ground-truth entities.
- Extracts "claimed" entities from summaries via spaCy + heuristics.
- Computes Jaccard similarity and unmapped entity ratio.
- Saves ETF features as a Hugging Face dataset on disk.
"""

from typing import Dict, Any, Set
from datasets import load_dataset, DatasetDict

from config import ETF_PROCESSED_DIR
from utils.logging_utils import get_logger
from utils.ast_utils import extract_entities_from_code
from utils.nlp_utils import (
    extract_summary_entities,
    calculate_jaccard,
    calculate_unmapped_ratio,
)

logger = get_logger(__name__)


def compute_etf_features_for_pair(code: str, summary: str) -> Dict[str, Any]:
    """
    Compute ETF metrics for a single (code, summary) pair.
    """
    funcs, classes, vars_ = extract_entities_from_code(code)
    code_entities: Set[str] = funcs.union(classes).union(vars_)

    summary_entities = extract_summary_entities(summary)
    jaccard = calculate_jaccard(code_entities, summary_entities)
    unmapped_ratio = calculate_unmapped_ratio(code_entities, summary_entities)

    return {
        "code_entities": list(code_entities),
        "summary_entities": list(summary_entities),
        "jaccard_similarity": float(jaccard),
        "unmapped_entity_ratio": float(unmapped_ratio),
    }


def run_etf_pipeline(input_hf_dataset: str, split: str = "train"):
    """
    Runs ETF feature extraction on a given HF dataset that contains
    columns 'code' and 'summary'.

    Args:
        input_hf_dataset: e.g. "your-org/summary-code-dataset"
        split: "train", "validation", or "test"
    """
    logger.info(f"Loading dataset {input_hf_dataset} split={split}")
    ds = load_dataset(input_hf_dataset, split=split)

    required_cols = ["code", "summary"]
    for col in required_cols:
        if col not in ds.column_names:
            raise ValueError(
                f"Expected column '{col}' in dataset, but not found. "
                f"Available: {ds.column_names}"
            )

    def _map_fn(example: Dict[str, Any]) -> Dict[str, Any]:
        code = example["code"]
        summary = example["summary"]
        feats = compute_etf_features_for_pair(code, summary)
        return feats

    logger.info("Computing ETF features...")
    processed = ds.map(
        _map_fn,
        desc="ETF Feature Extraction",
    )

    # Wrap in DatasetDict for uniform saving structure
    ds_dict = DatasetDict({split: processed})
    output_dir = ETF_PROCESSED_DIR / f"{input_hf_dataset.replace('/', '_')}"
    logger.info(f"Saving ETF dataset to {output_dir}")
    ds_dict.save_to_disk(str(output_dir))
    logger.info("ETF pipeline completed.")
