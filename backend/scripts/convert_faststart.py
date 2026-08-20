#!/usr/bin/env python3
"""
Convert MP4 video files to faststart (moov atom at head of file) for instant web playback.
Stream copy only (-c copy), so no re-encoding and zero quality loss.
"""

import argparse
import glob
import os
import shutil
import struct
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed


def is_faststart(filepath: str) -> bool:
    """Check if an MP4 file already has the moov atom placed before mdat."""
    try:
        with open(filepath, "rb") as f:
            while True:
                header = f.read(8)
                if len(header) < 8:
                    break
                size, box_type = struct.unpack(">I4s", header)
                if box_type == b"moov":
                    return True
                if box_type == b"mdat":
                    return False
                if size == 1:  # 64-bit box size
                    ext_size_bytes = f.read(8)
                    if len(ext_size_bytes) < 8:
                        break
                    ext_size = struct.unpack(">Q", ext_size_bytes)[0]
                    f.seek(ext_size - 16, 1)
                elif size == 0:  # Box extends to EOF
                    break
                else:
                    f.seek(size - 8, 1)
    except Exception:
        return False
    return False


def convert_file(file_path: str) -> tuple[str, bool, str]:
    """
    Remux a single MP4 file to faststart in-place using ffmpeg.
    Returns (file_path, success, message).
    """
    if is_faststart(file_path):
        return (file_path, True, "Already faststart")

    dir_name = os.path.dirname(file_path)
    base_name = os.path.basename(file_path)
    tmp_file = os.path.join(dir_name, f".tmp_fast_{base_name}")

    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel", "error",
        "-i", file_path,
        "-c", "copy",
        "-movflags", "+faststart",
        tmp_file,
    ]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if result.returncode != 0:
            if os.path.exists(tmp_file):
                os.remove(tmp_file)
            return (file_path, False, f"ffmpeg error: {result.stderr.strip()}")

        # Verify new file has faststart and is non-empty
        if not os.path.exists(tmp_file) or os.path.getsize(tmp_file) == 0 or not is_faststart(tmp_file):
            if os.path.exists(tmp_file):
                os.remove(tmp_file)
            return (file_path, False, "Verification failed on output file")

        # Atomic replacement
        shutil.move(tmp_file, file_path)
        return (file_path, True, "Converted")

    except Exception as e:
        if os.path.exists(tmp_file):
            try:
                os.remove(tmp_file)
            except OSError:
                pass
        return (file_path, False, f"Exception: {e}")


def main():
    parser = argparse.ArgumentParser(description="Convert MP4 files in directory to faststart.")
    parser.add_argument(
        "--dir",
        type=str,
        default="./data_aic",
        help="Root directory containing MP4 files (default: ./data_aic)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(16, (os.cpu_count() or 4)),
        help="Number of concurrent processes (default: up to 16)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Scan files and report status without converting",
    )
    args = parser.parse_args()

    root_dir = os.path.abspath(args.dir)
    print(f"Scanning MP4 files in {root_dir}...")

    files = glob.glob(os.path.join(root_dir, "**", "*.mp4"), recursive=True)
    total_files = len(files)
    print(f"Found {total_files} MP4 files.")

    if total_files == 0:
        return

    # Check status
    faststart_count = 0
    needs_conversion = []

    for f in files:
        if is_faststart(f):
            faststart_count += 1
        else:
            needs_conversion.append(f)

    print(f"Status: {faststart_count}/{total_files} already faststart. {len(needs_conversion)} need conversion.")

    if args.dry_run:
        print("Dry-run complete. No files were modified.")
        return

    if not needs_conversion:
        print("All files are already faststart! Nothing to do.")
        return

    print(f"Starting conversion of {len(needs_conversion)} files with {args.workers} workers...")
    t0 = time.time()
    converted_count = 0
    error_count = 0

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(convert_file, f): f for f in needs_conversion}
        done_count = 0

        for future in as_completed(futures):
            done_count += 1
            file_path, success, msg = future.result()
            if success:
                converted_count += 1
            else:
                error_count += 1
                print(f"\n[ERROR] {file_path}: {msg}", file=sys.stderr)

            # Simple progress reporting
            if done_count % 50 == 0 or done_count == len(needs_conversion):
                elapsed = time.time() - t0
                rate = done_count / elapsed if elapsed > 0 else 0
                print(f"Progress: {done_count}/{len(needs_conversion)} ({done_count*100//len(needs_conversion)}%) - {rate:.1f} files/s", end="\r")

    t1 = time.time()
    print(f"\nFinished in {t1 - t0:.2f}s.")
    print(f"Successfully converted: {converted_count}")
    if error_count > 0:
        print(f"Errors: {error_count}")


if __name__ == "__main__":
    main()
