# Full staged pipeline example (run from the backend directory):

# python scripts/prepare_data.py \
#         --folder Videos_L21_a \
#         --output_dir ../data_aic/keyframes_siglip \
#         --sample_rate 5.0 \
#         --diversity_threshold 0.80 \
#         --extractor siglip2 \
#         --parquet_dir ../data_aic/parquet_files \

# python scripts/prepare_data.py \
#         --folder Videos_L22_a \
#         --output_dir ../data_aic/keyframes_siglip \
#         --sample_rate 5.0 \
#         --diversity_threshold 0.80 \
#         --extractor siglip2 \
#         --parquet_dir ../data_aic/parquet_files \

# python scripts/prepare_data.py \
#         --folder Videos_L23_a \
#         --output_dir ../data_aic/keyframes_siglip \
#         --sample_rate 9.0 \
#         --diversity_threshold 0.80 \
#         --extractor siglip2 \
#         --scene_threshold 25 \
#         --parquet_dir ../data_aic/parquet_files \

# python scripts/prepare_data.py \
#         --folder Videos_L24_a \
#         --output_dir ../data_aic/keyframes_siglip \
#         --sample_rate 9.0 \
#         --diversity_threshold 0.80 \
#         --extractor siglip2 \
#         --scene_threshold 25 \
#         --parquet_dir ../data_aic/parquet_files \

python scripts/prepare_data.py \
        --folder Videos_L25_a \
        --output_dir ../data_aic/keyframes_siglip \
        --sample_rate 9.0 \
        --diversity_threshold 0.80 \
        --extractor siglip2 \
        --scene_threshold 25 \
        --parquet_dir ../data_aic/parquet_files \

# python scripts/prepare_data.py \
#         --folder Videos_L30_a \
#         --output_dir ../data_aic/keyframes_siglip \
#         --sample_rate 9.0 \
#         --diversity_threshold 0.85 \
#         --extractor siglip2 \
#         --scene_threshold 24 \
#         --parquet_dir ../data_aic/parquet_files \

# python scripts/prepare_data.py \
#         --folder Videos_L29_a \
#         --output_dir ../data_aic/keyframes_siglip \
#         --sample_rate 9.0 \
#         --diversity_threshold 0.85 \
#         --extractor siglip2 \
#         --scene_threshold 24 \
#         --parquet_dir ../data_aic/parquet_files \

# python scripts/prepare_data.py \
#         --folder Videos_L28_a \
#         --output_dir ../data_aic/keyframes_siglip \
#         --sample_rate 9.0 \
#         --diversity_threshold 0.90 \
#         --extractor siglip2 \
#         --scene_threshold 23 \
#         --parquet_dir ../data_aic/parquet_files \
