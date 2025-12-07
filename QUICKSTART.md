# Quick Start Guide

## Setup in 3 Steps

### 1. Install Dependencies
```powershell
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### 2. Create API Reference (if you don't have one)
```powershell
# Creates a basic API reference from common Python libraries
python create_api_reference.py
```

This creates `data/raw/python_api_reference/` with ~100 common APIs.

### 3. Run Data Pipelines
```powershell
# Option A: Automated (recommended)
python setup_datasets.py

# Option B: Manual
python pipelines/collubench_pipeline.py
# ... then run other pipelines individually
```

## What You Get

After running, you'll have:
```
data/processed/
├── collubench_features/      # Code features (logprobs, execution)
├── api_features/              # API validation metrics
└── fused_dataset/             # Combined dataset ready for training
    ├── train/
    ├── validation/
    └── test/
```

## Verify Setup

```python
from datasets import load_from_disk

# Load the fused dataset
ds = load_from_disk("data/processed/fused_dataset")
print(f"Train samples: {len(ds['train'])}")

# Check a sample
sample = ds['train'][0]
print(f"Features: {sample.keys()}")
print(f"Has hallucination: {sample['has_hallucination']}")
```

## Common Issues

**"API dataset not found"**
- Run `create_api_reference.py` first
- Or update `config.py` with your API dataset

**"ETF features missing"**
- This is expected if you skip ETF pipeline
- Features will default to 0.0 (fine for initial testing)

**"Column not found"**
- Check your dataset has the expected columns
- See `DATASET_SETUP.md` for column mapping

## Next Steps

1. **Create training script** - Load from `fused_dataset` and train `HybridTrustModel`
2. **Add ETF modality** - Generate summaries for Collu-Bench or use CodeSearchNet
3. **Tune hyperparameters** - Adjust model architecture in `models/hybrid_trust_model.py`

See `DATASET_SETUP.md` for detailed configuration options.
