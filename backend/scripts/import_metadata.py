import os
import argparse
import json
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq
from loguru import logger
import numpy as np

# Adjust sys.path to be able to import from backend
import sys
current_dir = os.path.dirname(os.path.abspath(__file__))
backend_dir = os.path.dirname(current_dir)
project_root = os.path.dirname(backend_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from backend.app.db.milvus_ops import milvus_service

REQUIRED_PARQUET_COLUMNS = {
    "video_source",
    "shot_id",
    "qwen_embedding",
    "ocr_text",
    "asr_text",
}


def validate_parquet_schema(file_path):
    columns = set(pq.read_schema(file_path).names)
    missing_columns = sorted(REQUIRED_PARQUET_COLUMNS - columns)
    if not ("visual_embedding" in columns or "siglip_embedding" in columns):
        missing_columns.append("visual_embedding (or siglip_embedding)")
    if not ("detected_objects" in columns or "detect_object" in columns):
        missing_columns.append("detected_objects (or detect_object)")
    if missing_columns:
        raise ValueError(
            f"Parquet {file_path} is missing required columns: "
            f"{', '.join(missing_columns)}"
        )

def process_parquet_file(file_path):
    logger.info(f"Processing file: {file_path}")
    validate_parquet_schema(file_path)
    try:
        df = pd.read_parquet(file_path)
    except Exception as e:
        logger.error(f"Failed to read parquet file {file_path}: {e}")
        raise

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
                try:
                    val = json.loads(val)
                except json.JSONDecodeError:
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
        if not record["video_source"] or not record["shot_id"]:
            raise ValueError(
                f"Row {idx} in {file_path} has an empty video_source or shot_id"
            )
        record["ocr_text"] = str(sanitize(row.get("ocr_text"), "")).lower()
        record["asr_text"] = str(sanitize(row.get("asr_text"), "")).lower()
        
        # Parquet has 'detected_objects' (or 'detect_object'), Milvus has 'detect_object'
        detect_obj = row.get("detect_object") if "detect_object" in row and not pd.isna(row.get("detect_object")) else row.get("detected_objects")
        record["detect_object"] = str(sanitize(detect_obj, "")).lower()
        
        # Parquet has 'visual_embedding' (or 'siglip_embedding'), Milvus has 'siglip_embedding'
        visual_emb = row.get("siglip_embedding") if "siglip_embedding" in row and not (isinstance(row.get("siglip_embedding"), float) and pd.isna(row.get("siglip_embedding"))) else row.get("visual_embedding")
        record["siglip_embedding"] = sanitize_embedding(visual_emb, milvus_service.siglip_dim)
        
        record["qwen_embedding"] = sanitize_embedding(row.get("qwen_embedding"), milvus_service.qwen_dim)
            
        data_to_insert.append(record)
    
    # Insert records into Milvus (id is auto-generated primary key)
    batch_size = 1000
    for i in range(0, len(data_to_insert), batch_size):
        batch = data_to_insert[i:i+batch_size]
        try:
            milvus_service.insert_data(batch)
        except Exception as e:
            logger.error(f"Failed to insert batch {i//batch_size} for file {file_path}: {e}")
            raise

    return len(data_to_insert)

def main():
    parser = argparse.ArgumentParser(description="Import metadata from parquet files into Milvus")
    parser.add_argument("--path_folder", type=str, required=True, help="Path to folder containing parquet files")
    parser.add_argument(
        "--recreate_collection",
        action="store_true",
        help="Drop and recreate the target collection before import.",
    )
    args = parser.parse_args()

    if not os.path.isdir(args.path_folder):
        logger.error(f"Directory {args.path_folder} does not exist.")
        return

    parquet_files = sorted(
        str(path)
        for path in Path(args.path_folder).rglob("*.parquet")
    )
    if not parquet_files:
        raise FileNotFoundError(
            f"No Parquet files found recursively under {args.path_folder}"
        )
    for file_path in parquet_files:
        validate_parquet_schema(file_path)
    logger.info(f"Validated {len(parquet_files)} Parquet schemas")

    # Connect to Milvus
    logger.info("Connecting to Milvus...")
    try:
        milvus_service.connect()
    except Exception as e:
        logger.error("Failed to connect to Milvus.")
        return
        
    logger.info(f"Target collection: {milvus_service.collection_name}")
    
    if (
        args.recreate_collection
        and milvus_service.client.has_collection(milvus_service.collection_name)
    ):
        logger.warning(
            f"Dropping collection {milvus_service.collection_name} before full import"
        )
        milvus_service.client.drop_collection(milvus_service.collection_name)

    # Ensure collection exists and matches the current schema.
    milvus_service.create_collection()

    logger.info(f"Found {len(parquet_files)} parquet files in {args.path_folder}")

    total_records = 0
    for file_path in parquet_files:
        total_records += process_parquet_file(file_path)
    logger.info(
        f"Import complete: inserted {total_records} records from "
        f"{len(parquet_files)} Parquet files"
    )

if __name__ == "__main__":
    main()
