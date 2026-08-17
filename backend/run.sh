# Full staged pipeline example (run from the backend directory):

python scripts/prepare_data.py \
        --folder Videos_L28_a \
        --output_dir ../data_aic/keyframes_siglip \
        --keyframe_mode fixed_interval \
        --keyframe_interval 1.25 \
        --parquet_dir ../data_aic/parquet_files \
