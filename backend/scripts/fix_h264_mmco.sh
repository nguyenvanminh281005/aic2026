#!/usr/bin/env bash
# =============================================================================
# fix_h264_mmco.sh
#
# Batch re-encode videos to fix H.264 "mmco: unref short failure" errors.
#
# The error comes from malformed memory management control operations (MMCO)
# in the H.264 bitstream — common in broadcast/capture recordings.
# Re-encoding with libx264 produces a clean, standard-compliant stream.
#
# Usage:
#   bash fix_h264_mmco.sh [INPUT_DIR] [OUTPUT_DIR] [OPTIONS]
#
# Arguments:
#   INPUT_DIR    Directory to scan for .mp4 / .avi files (recursive)
#                Default: ../data_aic
#   OUTPUT_DIR   Where to save the fixed videos (mirrors INPUT_DIR structure)
#                Default: ../data_aic_fixed
#
# Options:
#   --crf N         CRF quality (0=lossless, 18=near-lossless, 23=default, 28=small)
#                   Default: 18  (visually near-lossless)
#   --preset NAME   FFmpeg preset: ultrafast/superfast/veryfast/faster/fast/medium/slow
#                   Default: fast
#   --audio copy    Copy audio without re-encoding (default)
#   --audio aac     Re-encode audio to AAC 192k
#   --jobs N        Number of parallel FFmpeg jobs (default: 1)
#   --overwrite     Overwrite existing output files
#   --dry-run       Print commands without executing them
#   --help          Show this help
#
# Examples:
#   # Re-encode everything in ../data_aic → ../data_aic_fixed
#   bash fix_h264_mmco.sh
#
#   # Re-encode a specific folder, 4 parallel jobs, smaller file size
#   bash fix_h264_mmco.sh ../data_aic/Videos_K01 ../data_aic_fixed/Videos_K01 --crf 22 --jobs 4
#
#   # Dry-run to preview commands
#   bash fix_h264_mmco.sh ../data_aic ../data_aic_fixed --dry-run
# =============================================================================

set -euo pipefail

# --------------------------------------------------------------------------- #
# Defaults
# --------------------------------------------------------------------------- #
INPUT_DIR="../data_aic"
OUTPUT_DIR="../data_aic_fixed"
CRF=28
PRESET="fast"
AUDIO_MODE="copy"
JOBS=1
OVERWRITE=false
DRY_RUN=false

# --------------------------------------------------------------------------- #
# Argument parsing
# --------------------------------------------------------------------------- #
POSITIONAL=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --crf)       CRF="$2";        shift 2 ;;
        --preset)    PRESET="$2";     shift 2 ;;
        --audio)     AUDIO_MODE="$2"; shift 2 ;;
        --jobs)      JOBS="$2";       shift 2 ;;
        --overwrite) OVERWRITE=true;  shift   ;;
        --dry-run)   DRY_RUN=true;    shift   ;;
        --help)
            sed -n '4,55p' "$0" | sed 's/^# \?//'
            exit 0 ;;
        -*)
            echo "Unknown option: $1" >&2; exit 1 ;;
        *)
            POSITIONAL+=("$1"); shift ;;
    esac
done

[[ ${#POSITIONAL[@]} -ge 1 ]] && INPUT_DIR="${POSITIONAL[0]}"
[[ ${#POSITIONAL[@]} -ge 2 ]] && OUTPUT_DIR="${POSITIONAL[1]}"

INPUT_DIR="$(realpath "$INPUT_DIR")"
OUTPUT_DIR="$(realpath "$OUTPUT_DIR")"

# --------------------------------------------------------------------------- #
# Sanity checks
# --------------------------------------------------------------------------- #
if ! command -v ffmpeg &>/dev/null; then
    echo "ERROR: ffmpeg not found. Install with: sudo apt install ffmpeg" >&2
    exit 1
fi

if [[ ! -d "$INPUT_DIR" ]]; then
    echo "ERROR: Input directory not found: $INPUT_DIR" >&2
    exit 1
fi

# Build audio codec args
if [[ "$AUDIO_MODE" == "copy" ]]; then
    AUDIO_ARGS="-c:a copy"
elif [[ "$AUDIO_MODE" == "aac" ]]; then
    AUDIO_ARGS="-c:a aac -b:a 192k"
else
    echo "ERROR: Unknown --audio mode '$AUDIO_MODE'. Use 'copy' or 'aac'." >&2
    exit 1
fi

# --------------------------------------------------------------------------- #
# Collect input files
# --------------------------------------------------------------------------- #
mapfile -t VIDEO_FILES < <(find "$INPUT_DIR" -type f \( -iname "*.mp4" -o -iname "*.avi" \) | sort)

TOTAL=${#VIDEO_FILES[@]}
if [[ $TOTAL -eq 0 ]]; then
    echo "No .mp4 / .avi files found in: $INPUT_DIR"
    exit 0
fi

echo "=========================================================="
echo "  H.264 MMCO Fix — Batch Re-encode"
echo "=========================================================="
echo "  Input  : $INPUT_DIR"
echo "  Output : $OUTPUT_DIR"
echo "  Videos : $TOTAL"
echo "  CRF    : $CRF   (lower = better quality, larger file)"
echo "  Preset : $PRESET"
echo "  Audio  : $AUDIO_MODE"
echo "  Jobs   : $JOBS"
$DRY_RUN && echo "  Mode   : DRY RUN (no files will be written)"
echo "=========================================================="

# --------------------------------------------------------------------------- #
# Re-encode function
# --------------------------------------------------------------------------- #
encode_one() {
    local src="$1"
    local input_dir="$2"
    local output_dir="$3"
    local crf="$4"
    local preset="$5"
    local audio_args="$6"
    local dry_run="$7"
    local overwrite="$8"

    local rel="${src#"$input_dir"/}"
    local dst="$output_dir/$rel"
    dst="${dst%.*}.mp4"
    local dst_dir
    dst_dir="$(dirname "$dst")"

    if [[ -f "$dst" ]] && [[ "$overwrite" == "false" ]]; then
        echo "  [SKIP] Already exists: $dst"
        return 0
    fi

    if [[ "$dry_run" == "true" ]]; then
        echo "  [DRY ] ffmpeg -i \"$src\" -c:v libx264 -crf $crf -preset $preset $audio_args -map_metadata 0 \"$dst\""
        return 0
    fi

    mkdir -p "$dst_dir"
    echo "  [ENC ] $rel"

    local overwrite_flag=""
    [[ "$overwrite" == "true" ]] && overwrite_flag="-y"

    # shellcheck disable=SC2086
    ffmpeg -hide_banner -loglevel warning \
        $overwrite_flag \
        -i "$src" \
        -c:v libx264 \
        -crf "$crf" \
        -preset "$preset" \
        $audio_args \
        -map_metadata 0 \
        "$dst"

    local exit_code=$?
    if [[ $exit_code -ne 0 ]]; then
        echo "  [FAIL] $src (exit $exit_code)" >&2
        return 1
    fi

    local src_size dst_size ratio
    src_size=$(stat -c%s "$src" 2>/dev/null || echo 1)
    dst_size=$(stat -c%s "$dst"  2>/dev/null || echo 0)
    ratio=$(awk "BEGIN {printf \"%.1f\", $dst_size * 100 / $src_size}")
    echo "  [DONE] $rel  (${ratio}% of original size)"
}

export -f encode_one

# --------------------------------------------------------------------------- #
# Run
# --------------------------------------------------------------------------- #
FAILED=0
SUCCESS=0
IDX=0

if [[ $JOBS -le 1 ]]; then
    for f in "${VIDEO_FILES[@]}"; do
        IDX=$((IDX + 1))
        echo "[$IDX/$TOTAL]"
        if encode_one "$f" "$INPUT_DIR" "$OUTPUT_DIR" "$CRF" "$PRESET" "$AUDIO_ARGS" "$DRY_RUN" "$OVERWRITE"; then
            SUCCESS=$((SUCCESS + 1))
        else
            FAILED=$((FAILED + 1))
        fi
    done
else
    # GNU parallel if available, else xargs
    if command -v parallel &>/dev/null; then
        printf '%s\n' "${VIDEO_FILES[@]}" \
            | parallel -j "$JOBS" encode_one {} \
                "$INPUT_DIR" "$OUTPUT_DIR" "$CRF" "$PRESET" "$AUDIO_ARGS" "$DRY_RUN" "$OVERWRITE"
    else
        printf '%s\n' "${VIDEO_FILES[@]}" \
            | xargs -P "$JOBS" -I{} bash -c \
                'encode_one "$1" "$2" "$3" "$4" "$5" "$6" "$7" "$8"' _ \
                {} "$INPUT_DIR" "$OUTPUT_DIR" "$CRF" "$PRESET" "$AUDIO_ARGS" "$DRY_RUN" "$OVERWRITE"
    fi
fi

# --------------------------------------------------------------------------- #
# Summary
# --------------------------------------------------------------------------- #
echo ""
echo "=========================================================="
if $DRY_RUN; then
    echo "  Dry run complete. $TOTAL command(s) shown."
else
    echo "  Done.  Success: $SUCCESS   Failed: $FAILED   Total: $TOTAL"
    [[ $FAILED -gt 0 ]] && echo "  WARNING: $FAILED file(s) failed — check output above."
    echo "  Fixed videos saved to: $OUTPUT_DIR"
fi
echo "=========================================================="
