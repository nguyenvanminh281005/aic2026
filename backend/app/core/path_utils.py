import os
from typing import Optional
from backend.app.core.config import settings

def get_video_folder(prefix: str, vnum: int) -> str:
    """
    Determine the subfolder name based on the video prefix and number.
    Logic:
    0-99 -> suffix 'a'
    100-199 -> suffix 'b'
    ...
    """
    if 0 <= vnum < 100:
        suffix = "a"
    elif 100 <= vnum < 200:
        suffix = "b"
    elif 200 <= vnum < 300:
        suffix = "c"
    elif 300 <= vnum < 400:
        suffix = "d"
    elif 400 <= vnum < 500:
        suffix = "e"
    else:
        suffix = ""
    return f"Videos_{prefix}_{suffix}" if suffix else f"Videos_{prefix}"

def resolve_video_path(filename: str) -> Optional[str]:
    """
    Resolve the absolute path of a video file based on various naming conventions.
    Returns None if file is not found.
    """
    try:
        # 1. Try parsing as AIC format: "Videos_L21_a_L21_V001.mp4" 
        parts = filename.replace(".mp4", "").split("_")
        
        if len(parts) >= 5:
            prefix = parts[3]  # "L21"
            v_number_str = parts[4].replace("V", "")  # "001"
            
            if v_number_str.startswith("V"): 
                v_number_str = v_number_str[1:]
                
            if v_number_str.isdigit():
                v_number = int(v_number_str)

                folder = get_video_folder(prefix, v_number)
                
                if folder.startswith("Videos_K"):
                    video_path = os.path.join(settings.VIDEO_DIR, folder, "video", f"{v_number_str}.mp4")
                else:
                    video_path = os.path.join(settings.VIDEO_DIR, folder, "video", f"{prefix}_V{v_number_str}.mp4")

                if os.path.exists(video_path):
                    return video_path

        # 2. Try parsing as simple format: "L30_V008.mp4" or "K01_V001.mp4"
        parts = filename.replace(".mp4", "").split("_")
        if len(parts) == 2 and parts[1].startswith("V"):
            prefix = parts[0]  # "L30" or "K01"
            v_number_str = parts[1][1:]  # "008" or "001"
            
            if v_number_str.isdigit():
                v_number = int(v_number_str)

                if prefix.startswith("K"):
                    folder = f"Videos_{prefix}"
                    video_path = os.path.join(settings.VIDEO_DIR, folder, "video", f"{prefix}_V{v_number_str}.mp4")
                else:
                    folder = get_video_folder(prefix, v_number)
                    video_path = os.path.join(settings.VIDEO_DIR, folder, "video", f"{prefix}_V{v_number_str}.mp4")
                
                if not video_path.endswith(".mp4"):
                    video_path += ".mp4"

                if os.path.exists(video_path):
                    return video_path

        # 3. Fallback: try direct path relative to VIDEO_DIR
        video_path = os.path.join(settings.VIDEO_DIR, filename)
        if os.path.exists(video_path):
            return video_path

        # 4. Fallback: search in VIDEO_DIR for matching basename
        base_name = os.path.basename(filename)
        if not base_name.endswith(".mp4"):
            base_name += ".mp4"
        import glob
        matches = glob.glob(os.path.join(settings.VIDEO_DIR, "**", base_name), recursive=True)
        if matches and os.path.exists(matches[0]):
            return matches[0]
            
    except Exception as e:
        # print(f"Error resolving path for '{filename}': {e}")
        pass

    return None

