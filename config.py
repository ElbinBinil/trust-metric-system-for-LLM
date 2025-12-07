# config.py
"""
Global configuration for the Trust Metric System.

This file centralizes constants such as paths, sequence lengths,
and model names so that they can be tuned from a single place.
"""

from pathlib import Path

# Base directories
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# Processed dataset paths
COLLUBENCH_PROCESSED_DIR = PROCESSED_DATA_DIR / "collubench_features"
ETF_PROCESSED_DIR = PROCESSED_DATA_DIR / "etf_features"
API_PROCESSED_DIR = PROCESSED_DATA_DIR / "api_features"
FUSED_DATASET_DIR = PROCESSED_DATA_DIR / "fused_dataset"

# Sequence / tensor configs
MAX_SEQ_LEN = 512                # max tokens per code snippet
TOKEN_TYPE_VOCAB = {             # can be extended
    "Keyword": 1,
    "Identifier": 2,
    "Literal": 3,
    "Operator": 4,
    "Punctuation": 5,
    "Comment": 6,
    "Whitespace": 7,
    "Other": 8
}
PAD_LOGPROB_VALUE = 0.0
PAD_TOKEN_TYPE_VALUE = 0         # 0 = "no type / padding"

# Execution feedback embedding model
EXEC_EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EXEC_EMBEDDING_DIM = 384

# Hugging Face dataset names (you can adjust if your names differ)
COLLUBENCH_HF_NAME = "lt-asset/collu-bench"

# API reference dataset - choose one:
# Option 1: Use gorilla-llm's APIBench (if available)
# APIBENCH_HF_NAME = "gorilla-llm/APIBench"
# Option 2: Create your own (see DATASET_SETUP.md)
# Option 3: Use placeholder (API features will validate against empty set)
APIBENCH_HF_NAME = "gorilla-llm/APIBench"  # Update this to your actual dataset

# Random seed
RANDOM_SEED = 42
