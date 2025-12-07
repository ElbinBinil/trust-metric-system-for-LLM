# utils/api_utils.py
"""
Utilities for loading API reference (from CloudAPI/APIBench)
and computing API trust metrics.
"""

from typing import List, Set, Tuple
from pathlib import Path
from datasets import load_dataset, load_from_disk


def load_api_reference_from_hf(dataset_name: str, split: str = "train") -> Set[str]:
    """
    Load a set of valid API call strings from a Hugging Face dataset
    (e.g., CloudAPI-Bench / APIBench-style dataset) or local path.

    Assumes the dataset has a column like "api_call" or "api_name".
    You may customize this based on the actual dataset schema.
    
    Args:
        dataset_name: HuggingFace dataset name or local path to dataset
        split: Dataset split to load (default: "train")
    """
    # Check if it's a local path
    if Path(dataset_name).exists():
        ds_dict = load_from_disk(dataset_name)
        ds = ds_dict[split]
    else:
        ds = load_dataset(dataset_name, split=split)
    col_name = "api_call"
    if col_name not in ds.column_names:
        # Try a fallback
        if "api_name" in ds.column_names:
            col_name = "api_name"
        else:
            raise ValueError(
                f"No recognizable API column in dataset {dataset_name}. "
                f"Columns: {ds.column_names}"
            )
    api_set = set(ds[col_name])
    return api_set


def compute_api_trust_features(
    api_calls: List[str], reference_set: Set[str]
) -> Tuple[int, float]:
    """
    Given a list of extracted API calls and a reference set of valid calls,
    compute:
    - invalid_count: number of calls not in reference
    - api_trust_score: ratio of valid calls to total calls (1.0 = all valid)
    """
    if not api_calls:
        return 0, 1.0  # No external calls -> neutral/fully trusted

    total = len(api_calls)
    invalid = sum(1 for c in api_calls if c not in reference_set)
    valid = total - invalid
    api_trust_score = valid / total
    return invalid, api_trust_score
