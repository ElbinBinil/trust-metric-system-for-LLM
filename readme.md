### Phase 1: Multi-Modal Data Engineering

The data engineering pipeline transforms raw AI-generated responses into a unified
high-dimensional representation suitable for hybrid neural modeling.

1. **Code Modality (Collu-Bench)**  
   - Normalizes token-level log-probabilities into Z-scores.  
   - Pads each sequence to a fixed length (512 tokens).  
   - Embeds execution feedback (error messages, logs) using a sentence-transformer.  
   - Outputs:
     - `logprob_features`: (512,) tensor  
     - `execution_embedding`: (384,) tensor  
     - `token_labels`: (512,) hallucination localization labels  

2. **Summary Modality (ETF)**  
   - Extracts entities from code via AST (functions, classes, variables).  
   - Extracts claimed entities from summaries via spaCy and heuristics.  
   - Computes:
     - Jaccard similarity between code and summary entities.  
     - Unmapped entity ratio as a hallucination score.  

3. **API Modality (CloudAPI/APIBench)**  
   - Extracts external API calls via AST and import alias resolution.  
   - Validates these calls against a curated API reference set.  
   - Produces:
     - `invalid_api_count`  
     - `api_trust_score`  

4. **Data Fusion**  
   - Merges all three modalities into a single HuggingFace dataset.  
   - Each sample contains:
     - Code-level uncertainty features  
     - Execution semantics embedding  
     - Summary consistency metrics  
     - API realism metrics  
     - Ground truth hallucination labels  
