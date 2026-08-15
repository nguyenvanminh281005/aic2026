import os
import argparse
import pandas as pd
from loguru import logger
import math
import numpy as np

# Adjust sys.path to be able to import from backend
import sys
current_dir = os.path.dirname(os.path.abspath(__file__))
backend_dir = os.path.dirname(current_dir)
project_root = os.path.dirname(backend_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from backend.app.db.milvus_ops import milvus_service

def process_parquet_file(file_path):
    logger.info(f"Processing file: {file_path}")
    try:
        df = pd.read_parquet(file_path)
    except Exception as e:
        logger.error(f"Failed to read parquet file {file_path}: {e}")
        return

    # Check for expected columns
    expected_fields = ["video_source", "shot_id", "siglip_embedding", "qwen_embedding", "ocr_text", "asr_text", "detect_object"]
    
    # We will build a list of dictionaries to insert
    data_to_insert = []
    
    for idx, row in df.iterrows():
        # Handle nan values
        def sanitize(val, default):
            if pd.isna(val):
                return default
            return val

        # Ensure embeddings are lists of floats
        def sanitize_embedding(val, dim):
            if val is None or pd.isna(val) if not isinstance(val, (list, np.ndarray)) else False:
                # If embedding is missing, provide a dummy zero vector or skip (better to provide zero vector if schema requires)
                return [0.0] * dim
            if isinstance(val, str):
                import json
                try:
                    val = json.loads(val)
                except:
                    pass
            
            if isinstance(val, (list, np.ndarray)):
                val = list(val)
                if len(val) != dim:
                    logger.warning(f"Embedding dimension mismatch: expected {dim}, got {len(val)}")
                    # Padding or truncating to avoid Milvus errors, though this indicates a problem in the data
                    if len(val) < dim:
                        val = val + [0.0] * (dim - len(val))
                    else:
                        val = val[:dim]
                return [float(x) for x in val]
            return [0.0] * dim

        record = {}
        # Pre-fill all fields to prevent Milvus missing field errors
        record["video_source"] = str(sanitize(row.get("video_source"), ""))
        record["shot_id"] = str(sanitize(row.get("shot_id"), ""))
        record["ocr_text"] = str(sanitize(row.get("ocr_text"), "")).lower()
        record["asr_text"] = str(sanitize(row.get("asr_text"), "")).lower()
        
        # Parquet has 'detected_objects', Milvus has 'detect_object'
        record["detect_object"] = str(sanitize(row.get("detected_objects"), "")).lower()
        
        # Parquet has 'visual_embedding', Milvus has 'siglip_embedding'
        record["siglip_embedding"] = sanitize_embedding(row.get("visual_embedding"), milvus_service.siglip_dim)
        
        record["qwen_embedding"] = sanitize_embedding(row.get("qwen_embedding"), milvus_service.qwen_dim)
            
        # Optional: verify that at least one embedding is present? 
        # But we'll just insert whatever fields are mapped
        data_to_insert.append(record)
    
    # Insert in batches to avoid huge payloads
    batch_size = 1000
    for i in range(0, len(data_to_insert), batch_size):
        batch = data_to_insert[i:i+batch_size]
        try:
            milvus_service.insert_data(batch)
        except Exception as e:
            logger.error(f"Failed to insert batch {i//batch_size} for file {file_path}: {e}")

def main():
    parser = argparse.ArgumentParser(description="Import metadata from parquet files into Milvus")
    parser.add_argument("--path_folder", type=str, required=True, help="Path to folder containing parquet files")
    args = parser.parse_args()

    if not os.path.isdir(args.path_folder):
        logger.error(f"Directory {args.path_folder} does not exist.")
        return

    # Connect to Milvus
    logger.info("Connecting to Milvus...")
    try:
        milvus_service.connect()
    except Exception as e:
        logger.error("Failed to connect to Milvus.")
        return
        
    logger.info(f"Target collection: {milvus_service.collection_name}")
    
    # Ensure collection exists
    milvus_service.create_collection()

    parquet_files = [os.path.join(args.path_folder, f) for f in os.listdir(args.path_folder) if f.endswith('.parquet')]
    logger.info(f"Found {len(parquet_files)} parquet files in {args.path_folder}")

    for file_path in parquet_files:
        process_parquet_file(file_path)

if __name__ == "__main__":
    main()
