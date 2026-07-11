import os
import glob
import argparse
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import torch
from paddleocr import PaddleOCR
from vietocr.tool.predictor import Predictor
from vietocr.tool.config import Cfg
from loguru import logger

def run_pipeline(args):
    # Configuration
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")

    # Step 1: Initialize Detector (PaddleOCR)
    logger.info("Loading PaddleOCR detector...")
    # lang='vi' might download models if not present
    # Using minimal init args that seem compatible with installed version
    detector = PaddleOCR(lang="vi")

    # Step 2: Initialize Recognizer (VietOCR)
    logger.info("Loading VietOCR recognizer with stronger backbone...")
    config_name = 'vgg_seq2seq'  # Stronger model: seq2seq architecture
    cfg = Cfg.load_config_from_name(config_name)
    cfg['device'] = device
    # Optional: Adjust beamsearch or other params if needed
    cfg['cnn']['pretrained'] = True
    cfg['predictor']['beamsearch'] = True
    
    recognizer = Predictor(cfg)

    # Find images
    image_files = []
    if args.image_path:
        if os.path.isfile(args.image_path):
            image_files.append(args.image_path)
            logger.info(f"Processing single image: {args.image_path}")
        elif os.path.isdir(args.image_path):
            img_dir = args.image_path
            image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff']
            for ext in image_extensions:
                image_files.extend(glob.glob(os.path.join(img_dir, "**", ext), recursive=True))
            logger.info(f"Found {len(image_files)} images in directory {img_dir}")
        else:
            logger.error(f"Path not found: {args.image_path}")
            return
    else:
        IMG_DIR = "img"
        image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff']
        for ext in image_extensions:
            image_files.extend(glob.glob(os.path.join(IMG_DIR, "**", ext), recursive=True))
        logger.info(f"Found {len(image_files)} images in default dir {IMG_DIR}")

    for img_path in image_files:
        logger.info(f"Processing: {img_path}")
        try:
            process_image(img_path, detector, recognizer)
        except Exception as e:
            logger.error(f"Error processing {img_path}: {e}")

def process_image(img_path, detector, recognizer):
    img = Image.open(img_path).convert('RGB')
    img_np = np.array(img)

    # Detect boxes
    logger.info(f"Running PaddleOCR on {img_path}...")
    try:
        # Try calling without arguments first as arguments seem to cause issues
        dt_result = detector.predict(img_np)
    except Exception as e:
        logger.error(f"Failed to run detector.ocr: {e}")
        return

    boxes = []
    
    # Analyze result structure
    # Standard PaddleOCR (rec=True): [ [ [ [x,y],..], (text, conf) ], ... ] ] (wrapped in list for batch usually)
    # PaddleX might return a dict or object.
    
    if isinstance(dt_result, list):
        if len(dt_result) > 0:
            res_obj = dt_result[0]
            if isinstance(res_obj, list):
                # Standard list of lists
                # line: [ [box], (text, conf) ]
                for line in res_obj:
                    if isinstance(line, (list, tuple)) and len(line) >= 1:
                        boxes.append(line[0])
            elif isinstance(res_obj, dict) or hasattr(res_obj, 'keys'):
                # PaddleX dict?
                # Check for 'dt_polys' or 'dt_boxes'
                dt_boxes = res_obj.get('dt_polys') if isinstance(res_obj, dict) else getattr(res_obj, 'dt_polys', None)
                if dt_boxes is None:
                    dt_boxes = res_obj.get('dt_boxes') if isinstance(res_obj, dict) else getattr(res_obj, 'dt_boxes', None)
                
                if dt_boxes is not None:
                    if len(dt_boxes) > 0:
                        boxes = dt_boxes
                    else:
                        logger.info(f"No text detected in {img_path} (empty boxes).")
                else:
                    # Maybe it ran Rec only? 
                    logger.warning(f"Could not find boxes in result object keys: {res_obj.keys() if isinstance(res_obj, dict) else dir(res_obj)}")

    if not boxes:
        return

    # Sort boxes top-to-bottom, left-to-right
    def sort_boxes(boxes):
        if not boxes:
            return []
        
        # Sort by y_min first to facilitate line grouping
        boxes = sorted(boxes, key=lambda x: np.min(np.array(x)[:, 1]))
        
        sorted_boxes = []
        line_boxes = [boxes[0]]
        for i in range(1, len(boxes)):
            box = boxes[i]
            prev_box = line_boxes[-1]
            
            y1_min, y1_max = np.min(np.array(prev_box)[:, 1]), np.max(np.array(prev_box)[:, 1])
            y2_min, y2_max = np.min(np.array(box)[:, 1]), np.max(np.array(box)[:, 1])
            
            # Calculate vertical overlap
            overlap = max(0, min(y1_max, y2_max) - max(y1_min, y2_min))
            h1, h2 = y1_max - y1_min, y2_max - y2_min
            
            # If vertical overlap is significant, they are on the same line
            if overlap > min(h1, h2) * 0.5:
                line_boxes.append(box)
            else:
                # Sort current line by x_min
                line_boxes.sort(key=lambda x: np.min(np.array(x)[:, 0]))
                sorted_boxes.extend(line_boxes)
                line_boxes = [box]
        
        if line_boxes:
            line_boxes.sort(key=lambda x: np.min(np.array(x)[:, 0]))
            sorted_boxes.extend(line_boxes)
        return sorted_boxes

    boxes = sort_boxes(boxes)

    results = []
    logger.info(f"Detected {len(boxes)} text regions.")

    for box in boxes:
        # Crop logic
        pts = np.array(box, dtype=np.int32)
        x_min = max(0, int(np.min(pts[:, 0])))
        y_min = max(0, int(np.min(pts[:, 1])))
        x_max = min(img.width, int(np.max(pts[:, 0])))
        y_max = min(img.height, int(np.max(pts[:, 1])))
        
        # Add some padding?
        padding = 0
        x_min = max(0, x_min - padding)
        y_min = max(0, y_min - padding)
        x_max = min(img.width, x_max + padding)
        y_max = min(img.height, y_max + padding)

        if x_max <= x_min or y_max <= y_min:
            continue

        crop = img.crop((x_min, y_min, x_max, y_max))
        
        # Recognize text
        # vietocr predict takes PIL image
        text = recognizer.predict(crop)
        
        results.append({
            "box": box,
            "text": text
        })
        print(f"  - Text: {text}")

    # Join results into a single string
    full_text = " ".join([r["text"] for r in results])
    logger.info(f"Final OCR result for {img_path}:")
    print(f"\n{full_text}\n")

    if results:
        save_path = build_annotated_path(img_path)
        save_annotated_image(img.copy(), results, save_path)

    # Optional: Save results to a file or JSON
    # For now, just logging to console is done above.


def build_annotated_path(img_path: str) -> str:
    base, ext = os.path.splitext(img_path)
    return f"{base}_annotated{ext or '.jpg'}"


def save_annotated_image(img: Image.Image, results, save_path: str) -> None:
    draw = ImageDraw.Draw(img)
    font = _load_font(img.width)
    for item in results:
        pts = np.array(item["box"], dtype=np.float32)
        xy = [(float(x), float(y)) for x, y in pts]
        draw.polygon(xy, outline="lime", width=2)

        text = item["text"]
        if not text:
            continue

        x_min = float(np.min(pts[:, 0]))
        y_min = float(np.min(pts[:, 1]))
        draw.text((x_min, y_min - font.size), text, fill="yellow", font=font)

    img.save(save_path)
    logger.info(f"Annotated image saved to {save_path}")


def _load_font(img_width: int) -> ImageFont.FreeTypeFont:
    size = max(12, img_width // 80)
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size=size)
    except Exception:
        return ImageFont.load_default()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run OCR pipeline test")
    parser.add_argument("--image_path", "-i", type=str, help="Path to specific image or directory", default=None)
    args = parser.parse_args()
    run_pipeline(args)
