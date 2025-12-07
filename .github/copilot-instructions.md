# Trust Metric System - AI Coding Agent Guide

## Architecture Overview

This is a **multi-modal AI hallucination detection system** that processes code outputs through three distinct modality pipelines, then fuses them for hybrid neural training.

**Phase 1 (Data Engineering)**: Transform raw datasets → feature tensors
**Phase 2 (Model Training)**: Hybrid CNN+MLP on fused features → hallucination classifier

### Pipeline Flow
```
Raw Data (Collu-Bench/ETF/APIBench)
  ↓
[collubench_pipeline] → logprob features + execution embeddings
[etf_pipeline]        → entity similarity metrics
[apibench_pipeline]   → API trust scores
  ↓
[fusion_pipeline]     → unified dataset
  ↓
[hybrid_trust_model]  → binary hallucination prediction
```

## Critical Configuration

All paths, dimensions, and model names are centralized in `config.py`. **Always import from config** rather than hardcoding:
- `MAX_SEQ_LEN = 512` - token sequence padding length
- `EXEC_EMBEDDING_DIM = 384` - sentence-transformer output size  
- `DATA_DIR`, `PROCESSED_DATA_DIR` - all data directories
- `COLLUBENCH_HF_NAME`, `APIBENCH_HF_NAME` - HuggingFace dataset identifiers

## Key Conventions

### Dataset Column Names
- Collu-Bench expects: `model_output`, `token_logprobs`, `hallucination_token_index`, `execution`
- ETF datasets expect: `code`, `summary`
- API datasets expect: `code` column only

### Feature Naming
Fused dataset contains these standardized columns:
- `logprob_features` (512,) - Z-normalized token log-probs
- `token_labels` (512,) - binary hallucination localization
- `execution_embedding` (384,) - sentence-transformer embedding of execution logs
- `jaccard_similarity`, `unmapped_entity_ratio` - ETF metrics
- `invalid_api_count`, `api_trust_score` - API validation metrics
- `has_hallucination` - binary label (0 or 1)

### AST-Based Extraction
- `utils/ast_utils.py` handles all code parsing with three visitors:
  - `EntityCollector` - extracts functions/classes/variables for ETF
  - `ImportCollector` - builds alias map (e.g., `pd` → `pandas`)
  - `CallCollector` - resolves API calls using alias map (e.g., `pd.DataFrame` → `pandas.DataFrame`)
- Always wrap AST parsing in try-except for syntax errors

### Pipeline Independence
Each pipeline (`collubench`, `etf`, `apibench`) saves to separate directories under `data/processed/`. The `fusion_pipeline` assumes:
1. All datasets have matching splits (`train`, `validation`, `test`)
2. Samples are aligned by index position (not by ID join)
3. Missing auxiliary features (ETF/API) are filled with defaults

## Running Pipelines

```powershell
# Phase 1: Run each modality pipeline independently
python pipelines/collubench_pipeline.py  # Requires Collu-Bench dataset
python pipelines/etf_pipeline.py         # Requires dataset with code+summary
python pipelines/apibench_pipeline.py    # Requires API reference dataset

# Phase 1E: Fuse all features
python pipelines/fusion_pipeline.py

# Note: Update fusion_pipeline.py paths before running (lines 75-76)
```

### Model Initialization
`models/hybrid_trust_model.py` expects these exact input tensors:
```python
HybridTrustModel().forward(
    logprob_features,      # (batch, 512)
    execution_embedding,   # (batch, 384)
    jaccard_similarity,    # (batch,) scalar
    unmapped_entity_ratio, # (batch,) scalar
    invalid_api_count,     # (batch,) scalar
    api_trust_score        # (batch,) scalar
)
```

## External Dependencies

### Pre-trained Models
- `sentence-transformers/all-MiniLM-L6-v2` - for execution feedback embeddings (loaded lazily in `utils/execution_embeddings.py`)
- `en_core_web_sm` (spaCy) - for NLP entity extraction (loaded lazily in `utils/nlp_utils.py`)

Install spaCy model: `python -m spacy download en_core_web_sm`

### HuggingFace Datasets
- `lt-asset/collu-bench` - main code hallucination dataset
- API reference dataset (placeholder in `config.py` - must be updated)

## Common Patterns

### Padding/Truncation
Use `pad_or_truncate()` from `collubench_pipeline.py` for consistent tensor shapes. Always pad with semantically meaningful values:
- Log-probs: `PAD_LOGPROB_VALUE = 0.0`
- Token types: `PAD_TOKEN_TYPE_VALUE = 0`

### Normalization
Log-probabilities are Z-score normalized per sample: `(x - mean) / std` (see `normalize_logprobs()`)

### Filtering Invalid Samples
Pipelines use `ok_sample` boolean flag to mark valid samples, then filter before saving:
```python
processed = ds.map(_map_fn, remove_columns=ds.column_names)
processed = processed.filter(lambda ex: ex["ok_sample"] is True)
```

### Logging
Use `utils/logging_utils.get_logger(__name__)` for consistent timestamp formatting. All pipelines log:
- Start/completion messages
- Dataset loading paths
- Feature computation progress

## Debugging Tips

- Check column names first: pipelines raise `ValueError` if required columns are missing
- For AST failures: wrap in try-except and return empty sets/lists
- Dataset alignment issues: verify all processed datasets have same split names and lengths
- Embedding dimensions: ensure `EXEC_EMBEDDING_DIM` matches sentence-transformer output

## Future Extensions

Code contains TODOs for:
- Token-level hallucination tagging (separate model head)
- ID-based dataset joins (vs. index alignment)
- Custom API reference datasets (update `APIBENCH_HF_NAME`)
- ETF/API path configuration in fusion pipeline (lines 75-76)
