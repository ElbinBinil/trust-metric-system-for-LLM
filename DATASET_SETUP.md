# Dataset Configuration Guide

## Quick Start (Minimal Setup)

If you just want to get started quickly with only Collu-Bench:

```powershell
# 1. Run the setup script (uses Collu-Bench for code + API features)
python setup_datasets.py
```

This will:
- ✓ Process Collu-Bench for code features (logprobs, execution embeddings)
- ✓ Extract API calls from Collu-Bench code
- ⚠ Skip ETF features (will default to 0.0)
- ✓ Create fused dataset ready for training

---

## Full Multi-Modal Setup

### 1. Configure API Reference Dataset

**Option A: Use an existing API benchmark**

Edit `config.py`:
```python
# Replace placeholder with actual dataset
APIBENCH_HF_NAME = "gorilla-llm/APIBench"  # Example
```

**Option B: Create your own API reference**

Create a simple HuggingFace dataset with standard library APIs:
```python
# create_api_reference.py
from datasets import Dataset
import inspect

# Extract Python standard library APIs
apis = [
    "pandas.DataFrame", "pandas.read_csv", "pandas.concat",
    "numpy.array", "numpy.zeros", "numpy.mean",
    "torch.tensor", "torch.nn.Linear", "torch.optim.Adam",
    # ... add more
]

ds = Dataset.from_dict({"api_call": apis})
ds.push_to_hub("your-username/python-stdlib-apis")
```

Then update `config.py`:
```python
APIBENCH_HF_NAME = "your-username/python-stdlib-apis"
```

### 2. Configure ETF Dataset (Code + Summary)

**Option A: Use CodeSearchNet**

```python
# In setup_datasets.py, line 73
ETF_DATASET_NAME = "code-search-net/code_search_net"
```

Note: You may need to map columns - CodeSearchNet has `func_code_string` and `func_documentation_string`

**Option B: Generate summaries for Collu-Bench**

Create a script to add summaries:
```python
# generate_summaries.py
from datasets import load_dataset
import openai  # or any LLM

ds = load_dataset("lt-asset/collu-bench", split="train")

def add_summary(example):
    code = example["model_output"]
    # Generate summary using LLM
    summary = generate_summary(code)  # Your LLM call
    return {"code": code, "summary": summary}

ds_with_summaries = ds.map(add_summary)
ds_with_summaries.push_to_hub("your-username/collu-bench-with-summaries")
```

Then in `setup_datasets.py`:
```python
ETF_DATASET_NAME = "your-username/collu-bench-with-summaries"
```

**Option C: Skip ETF (not recommended)**

Leave `ETF_DATASET_NAME = None` in `setup_datasets.py`. The fusion pipeline will set:
- `jaccard_similarity = 0.0`
- `unmapped_entity_ratio = 0.0`

### 3. Run the Full Pipeline

```powershell
# Option 1: Use the automated setup script
python setup_datasets.py

# Option 2: Run pipelines individually
python pipelines/collubench_pipeline.py
python -c "from pipelines.apibench_pipeline import run_api_pipeline; from config import COLLUBENCH_HF_NAME; [run_api_pipeline(COLLUBENCH_HF_NAME, s) for s in ['train', 'validation', 'test']]"
# (Configure ETF dataset first)
python -c "from pipelines.etf_pipeline import run_etf_pipeline; [run_etf_pipeline('your-etf-dataset', s) for s in ['train', 'validation', 'test']]"
python pipelines/fusion_pipeline.py  # After updating paths on lines 110-111
```

---

## Verification

After running, check:

```powershell
# Check processed data directories
ls data/processed/

# Expected structure:
# collubench_features/
# api_features/
#   └── lt-asset_collu-bench/
# etf_features/
#   └── your-dataset-name/
# fused_dataset/
#     ├── train/
#     ├── validation/
#     └── test/
```

Load and inspect the fused dataset:
```python
from datasets import load_from_disk

ds = load_from_disk("data/processed/fused_dataset")
print(ds)
# Check a sample
sample = ds["train"][0]
print(sample.keys())  # Should have all features
```

---

## Troubleshooting

### "No column 'code' found"
- Your dataset doesn't have the expected column name
- Check actual columns: `dataset.column_names`
- Map to expected names before running pipeline

### "API reference dataset not found"
- Update `config.py` with valid `APIBENCH_HF_NAME`
- Or create your own API reference dataset (see above)

### "Splits don't match in fusion"
- All three pipelines must process the same splits
- Ensure train/validation/test exist in all source datasets
- Or modify pipelines to handle missing splits gracefully

### "Import alias resolution fails"
- Some code uses complex imports that AST can't resolve
- These will be extracted as-is (e.g., just `DataFrame` not `pandas.DataFrame`)
- The API validation will mark them as unknown

---

## Column Mapping Examples

If your datasets have different column names, create a wrapper:

```python
# In setup_datasets.py or a new script
from datasets import load_dataset

def prepare_etf_dataset(dataset_name):
    ds = load_dataset(dataset_name)
    
    # Map columns to expected names
    ds = ds.rename_column("source_code", "code")
    ds = ds.rename_column("description", "summary")
    
    return ds

# Then use this instead of run_etf_pipeline directly
```

---

## Recommended Configuration for Quick Start

1. **Use Collu-Bench** for code modality ✓ (already configured)
2. **Use Collu-Bench** for API extraction ✓ (works with setup_datasets.py)
3. **Skip ETF initially** - Get baseline working first
4. **Add ETF later** - Generate summaries or find appropriate dataset

This gives you a working pipeline with 2 out of 3 modalities, which is sufficient for initial experiments.
