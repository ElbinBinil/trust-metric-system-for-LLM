# pipelines/apibench_pipeline.py
"""
Phase 1D: API Modality Pipeline (CloudAPI/APIBench Processing).

This script:
- Loads a code dataset (e.g., Collu-Bench or your own).
- Extracts API calls via AST and alias resolution.
- Validates API calls against a reference set (APIBench).
- Produces API trust features (invalid count, trust ratio).
"""

from typing import Dict, Any
from datasets import load_dataset, DatasetDict

from config import (
    APIBENCH_HF_NAME,
    API_PROCESSED_DIR,
)
from utils.logging_utils import get_logger
from utils.ast_utils import extract_api_calls_from_code
from utils.api_utils import load_api_reference_from_hf, compute_api_trust_features

logger = get_logger(__name__)


def run_api_pipeline(input_hf_dataset: str, split: str = "train"):
    """
    Compute API trust features for a dataset of code snippets.

    Args:
        input_hf_dataset: name of HF dataset containing "code"
        split: split name
    """
    logger.info(f"Loading code dataset {input_hf_dataset} split={split}")
    ds = load_dataset(input_hf_dataset, split=split)

    if "code" not in ds.column_names:
        raise ValueError(
            f"Expected column 'code' in dataset {input_hf_dataset}, "
            f"but found {ds.column_names}"
        )

    logger.info(f"Loading API reference set from {APIBENCH_HF_NAME}")
    api_ref_set = load_api_reference_from_hf(APIBENCH_HF_NAME)

    def _map_fn(example: Dict[str, Any]) -> Dict[str, Any]:
        code = example["code"]
        api_calls = extract_api_calls_from_code(code)
        invalid_count, api_trust = compute_api_trust_features(api_calls, api_ref_set)

        return {
            "api_calls": api_calls,
            "invalid_api_count": int(invalid_count),
            "api_trust_score": float(api_trust),
        }

    logger.info("Computing API trust features...")
    processed = ds.map(
        _map_fn,
        desc="API Feature Extraction",
    )

    ds_dict = DatasetDict({split: processed})
    output_dir = API_PROCESSED_DIR / f"{input_hf_dataset.replace('/', '_')}"
    logger.info(f"Saving API features to {output_dir}")
    ds_dict.save_to_disk(str(output_dir))
    logger.info("API pipeline completed.")
