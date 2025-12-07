# setup_datasets.py
"""
Helper script to configure and run all data pipelines.
Adjust the dataset names and splits as needed.
"""

import os
# Disable TensorFlow in transformers (we only use PyTorch)
os.environ['USE_TF'] = '0'
os.environ['USE_TORCH'] = '1'

from pathlib import Path
from pipelines.collubench_pipeline import run_collubench_pipeline
from pipelines.apibench_pipeline import run_api_pipeline
from pipelines.etf_pipeline import run_etf_pipeline
from pipelines.fusion_pipeline import run_fusion_pipeline
from config import COLLUBENCH_HF_NAME, API_PROCESSED_DIR, ETF_PROCESSED_DIR
from utils.logging_utils import get_logger

logger = get_logger(__name__)


def setup_all_pipelines():
    """
    Run all data pipelines in sequence.
    
    Configuration needed:
    1. Update ETF_DATASET_NAME if you have a code+summary dataset
    2. Update APIBENCH reference in config.py
    3. Uncomment the pipeline sections you want to run
    """
    
    # ==========================================
    # STEP 1: Collu-Bench (Code Modality)
    # ==========================================
    logger.info("=" * 60)
    logger.info("STEP 1: Processing Collu-Bench (Code Modality)")
    logger.info("=" * 60)
    
    try:
        run_collubench_pipeline()
        logger.info("✓ Collu-Bench pipeline completed successfully")
    except Exception as e:
        logger.error(f"✗ Collu-Bench pipeline failed: {e}")
        return
    
    # ==========================================
    # STEP 2: API Pipeline
    # ==========================================
    logger.info("\n" + "=" * 60)
    logger.info("STEP 2: Processing API Features")
    logger.info("=" * 60)
    
    # Using Collu-Bench as source for API extraction
    # (it has 'code' which is all we need)
    try:
        logger.info("Running API pipeline for train split...")
        run_api_pipeline(COLLUBENCH_HF_NAME, split="train")
        
        logger.info("Running API pipeline for validation split...")
        run_api_pipeline(COLLUBENCH_HF_NAME, split="validation")
        
        logger.info("Running API pipeline for test split...")
        run_api_pipeline(COLLUBENCH_HF_NAME, split="test")
        
        logger.info("✓ API pipeline completed successfully")
    except Exception as e:
        logger.error(f"✗ API pipeline failed: {e}")
        logger.warning("Continuing without API features (will use defaults)")
    
    # ==========================================
    # STEP 3: ETF Pipeline (Optional)
    # ==========================================
    logger.info("\n" + "=" * 60)
    logger.info("STEP 3: Processing ETF Features (Code-Summary)")
    logger.info("=" * 60)
    
    # TODO: Configure this with your actual code+summary dataset
    ETF_DATASET_NAME = None  # e.g., "code-search-net/code_search_net"
    
    if ETF_DATASET_NAME:
        try:
            logger.info("Running ETF pipeline for train split...")
            run_etf_pipeline(ETF_DATASET_NAME, split="train")
            
            logger.info("Running ETF pipeline for validation split...")
            run_etf_pipeline(ETF_DATASET_NAME, split="validation")
            
            logger.info("Running ETF pipeline for test split...")
            run_etf_pipeline(ETF_DATASET_NAME, split="test")
            
            logger.info("✓ ETF pipeline completed successfully")
        except Exception as e:
            logger.error(f"✗ ETF pipeline failed: {e}")
            logger.warning("Continuing without ETF features (will use defaults)")
    else:
        logger.warning("⚠ ETF_DATASET_NAME not configured - skipping ETF pipeline")
        logger.info("ETF features will default to 0.0 in fusion")
    
    # ==========================================
    # STEP 4: Fusion Pipeline
    # ==========================================
    logger.info("\n" + "=" * 60)
    logger.info("STEP 4: Fusing All Features")
    logger.info("=" * 60)
    
    # Determine which auxiliary datasets exist
    api_dir = API_PROCESSED_DIR / f"{COLLUBENCH_HF_NAME.replace('/', '_')}"
    etf_dir = ETF_PROCESSED_DIR / f"{ETF_DATASET_NAME.replace('/', '_')}" if ETF_DATASET_NAME else None
    
    logger.info(f"Looking for API features at: {api_dir}")
    if etf_dir:
        logger.info(f"Looking for ETF features at: {etf_dir}")
    
    # Import and modify fusion pipeline
    from pipelines import fusion_pipeline
    
    # Monkey-patch the paths (or you can manually edit fusion_pipeline.py)
    original_run = fusion_pipeline.run_fusion_pipeline
    
    def patched_run():
        from pipelines.fusion_pipeline import fuse_collubench_with_aux
        from config import COLLUBENCH_PROCESSED_DIR, FUSED_DATASET_DIR
        
        fused = fuse_collubench_with_aux(
            collubench_path=str(COLLUBENCH_PROCESSED_DIR),
            etf_path=str(etf_dir) if etf_dir and etf_dir.exists() else None,
            api_path=str(api_dir) if api_dir.exists() else None,
        )
        
        logger.info(f"Saving fused dataset to {FUSED_DATASET_DIR}")
        fused.save_to_disk(str(FUSED_DATASET_DIR))
        logger.info("Data fusion complete. Phase 1 ready for Phase 2.")
    
    try:
        patched_run()
        logger.info("✓ Fusion pipeline completed successfully")
    except Exception as e:
        logger.error(f"✗ Fusion pipeline failed: {e}")
        return
    
    # ==========================================
    # Summary
    # ==========================================
    logger.info("\n" + "=" * 60)
    logger.info("DATASET SETUP COMPLETE!")
    logger.info("=" * 60)
    logger.info(f"Fused dataset saved to: {Path('data/processed/fused_dataset').absolute()}")
    logger.info("\nNext steps:")
    logger.info("1. Create a training script (train.py)")
    logger.info("2. Load dataset from data/processed/fused_dataset/")
    logger.info("3. Train the HybridTrustModel")
    

if __name__ == "__main__":
    setup_all_pipelines()
