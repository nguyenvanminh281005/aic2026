# Full staged pipeline example (run from the backend directory):
# python scripts/prepare_data.py \
#         --folder Videos_L21_a \
#         --output_dir ../data_aic/keyframes_siglip \
#         --parquet_dir ../data_aic/parquet_files \
#         --extractor siglip2 \
#         --scene_threshold 27 \
#         --sample_rate 5.0 \
#         --diversity_threshold 0.80 \
#         --hf_cache_dir ../data/cache \
#         --cuda_visible_devices 4 \
#         --ocr_model_dir ../../model/qwen3.5_9B_r_16_alpha_32_aio

# python scripts/extract_keyframes_siglip.py \
#         --video_path /mnt/data/KHTN2023/AIC2026/data_aic/Videos_L23_a/video/L23_V001.mp4 \
#         --scene_threshold 27 \
#         --sample_rate 5.0 \
#         --diversity_threshold 0.80 \
#         --output_dir ../data_aic/keyframes_siglip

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
#         --folder Videos_L22_a \
#         --output_dir ../data_aic/keyframes_siglip \
#         --sample_rate 9.0 \
#         --diversity_threshold 0.80 \
#         --extractor siglip2 \
#         --scene_threshold 25 \
#         --parquet_dir ../data_aic/parquet_files \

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
