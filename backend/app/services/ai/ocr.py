from typing import List, Tuple, Union, Dict, Any
import numpy as np
from PIL import Image
from paddleocr import PaddleOCR
from vietocr.tool.predictor import Predictor
from vietocr.tool.config import Cfg
from backend.app.services.ai.base import BaseAIModel
from loguru import logger

class OCRService(BaseAIModel):
    def __init__(self, lang: str = 'vi', use_angle_cls: bool = True, vietocr_config: str = 'vgg_transformer'):
        super().__init__()
        self.lang = lang
        self.use_angle_cls = use_angle_cls
        self.vietocr_config = vietocr_config
        self._recognizer = None

    def load_model(self):
        """Load PaddleOCR detector and VietOCR recognizer."""
        if not self.is_loaded:
            logger.info(f"Loading PaddleOCR detector with lang={self.lang} on {self.device}")
            try:
                # PaddleOCR for text detection only
                use_gpu = (self.device == 'cuda')
                self._model = PaddleOCR(
                    use_angle_cls=self.use_angle_cls, 
                    lang=self.lang,)
                logger.info(f"PaddleOCR detector loaded successfully on {self.device}.")
                
                # Load VietOCR for text recognition
                logger.info(f"Loading VietOCR recognizer ({self.vietocr_config}) on {self.device}")
                cfg = Cfg.load_config_from_name(self.vietocr_config)
                cfg['device'] = self.device
                cfg['cnn']['pretrained'] = False  # Will use downloaded weights from from_pretrained
                cfg['predictor']['beamsearch'] = False  # Faster inference
                self._recognizer = Predictor(cfg)
                logger.info(f"VietOCR recognizer loaded successfully on {self.device}.")
                
            except Exception as e:
                logger.error(f"Failed to load OCR models: {e}")
                raise e

    def _sort_boxes(self, boxes: List) -> List:
        """
        Sort detected boxes from top-to-bottom, left-to-right for natural reading order.
        Groups boxes into lines based on vertical overlap, then sorts each line horizontally.
        """
        if not boxes:
            return []
        
        # Sort by y_min first to facilitate line grouping
        boxes = sorted(boxes, key=lambda x: np.min(np.array(x)[:, 1]))
        
        sorted_boxes = []
        line_boxes = [boxes[0]]
        
        for i in range(1, len(boxes)):
            box = boxes[i]
            prev_box = line_boxes[-1]
            
            # Calculate vertical positions
            y1_min, y1_max = np.min(np.array(prev_box)[:, 1]), np.max(np.array(prev_box)[:, 1])
            y2_min, y2_max = np.min(np.array(box)[:, 1]), np.max(np.array(box)[:, 1])
            
            # Calculate vertical overlap
            overlap = max(0, min(y1_max, y2_max) - max(y1_min, y2_min))
            h1, h2 = y1_max - y1_min, y2_max - y2_min
            
            # If vertical overlap is significant, they are on the same line
            if overlap > min(h1, h2) * 0.5:
                line_boxes.append(box)
            else:
                # Sort current line by x_min (left to right)
                line_boxes.sort(key=lambda x: np.min(np.array(x)[:, 0]))
                sorted_boxes.extend(line_boxes)
                line_boxes = [box]
        
        # Don't forget the last line
        if line_boxes:
            line_boxes.sort(key=lambda x: np.min(np.array(x)[:, 0]))
            sorted_boxes.extend(line_boxes)
        
        return sorted_boxes

    def _crop_box(self, image: Image.Image, box: List, padding: int = 5) -> Image.Image:
        """Crop image region based on detected box coordinates with better preprocessing."""
        pts = np.array(box, dtype=np.int32)
        x_min = max(0, int(np.min(pts[:, 0])) - padding)
        y_min = max(0, int(np.min(pts[:, 1])) - padding)
        x_max = min(image.width, int(np.max(pts[:, 0])) + padding)
        y_max = min(image.height, int(np.max(pts[:, 1])) + padding)
        
        if x_max <= x_min or y_max <= y_min:
            return None
        
        cropped = image.crop((x_min, y_min, x_max, y_max))
        
        # Ensure minimum height for better recognition
        if cropped.height < 32:
            new_width = int(cropped.width * (32 / cropped.height))
            cropped = cropped.resize((new_width, 32), Image.LANCZOS)
        
        return cropped

    def extract_text(self, image: Union[Image.Image, np.ndarray]) -> List[Tuple[str, float]]:
        """
        Extract text from an image using 2-step pipeline:
        1. Detect text boxes with PaddleOCR
        2. Recognize text in each box with VietOCR
        3. Sort boxes in reading order (top-to-bottom, left-to-right)
        
        Returns a list of tuples: (text_content, confidence_score)
        """
        self.check_loaded()
        
        # Convert to PIL Image if needed
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        elif not isinstance(image, Image.Image):
            raise ValueError("Input must be PIL Image or numpy array")
        
        # Step 1: Detect text boxes with PaddleOCR
        img_np = np.array(image)
        logger.debug("Running PaddleOCR detection...")
        
        try:
            # Use full OCR but only take the box coordinates, ignore PaddleOCR's text recognition
            dt_result = self._model.ocr(img_np)
        except Exception as e:
            logger.error(f"PaddleOCR detection failed: {e}")
            return []
        
        # Extract boxes from result
        boxes = []
        if isinstance(dt_result, list) and len(dt_result) > 0:
            res_obj = dt_result[0]
            if isinstance(res_obj, list):
                # Standard OCR result format: [[[box], (text, conf)], ...]
                # Extract only the boxes
                boxes = [item[0] for item in res_obj if len(item) > 0]
            elif isinstance(res_obj, dict) or hasattr(res_obj, 'keys'):
                # PaddleX dict format
                dt_boxes = res_obj.get('dt_polys') if isinstance(res_obj, dict) else getattr(res_obj, 'dt_polys', None)
                if dt_boxes is None:
                    dt_boxes = res_obj.get('dt_boxes') if isinstance(res_obj, dict) else getattr(res_obj, 'dt_boxes', None)
                if dt_boxes is not None:
                    boxes = dt_boxes
        
        if not boxes:
            logger.info("No text boxes detected in image")
            return []
        
        logger.debug(f"Detected {len(boxes)} text boxes")
        
        # Step 2: Sort boxes in reading order
        sorted_boxes = self._sort_boxes(boxes)
        
        # Step 3: Recognize text in each box with VietOCR
        extracted_data = []
        for box in sorted_boxes:
            crop = self._crop_box(image, box, padding=5)
            if crop is None:
                continue
            
            try:
                text = self._recognizer.predict(crop)
                # VietOCR doesn't return confidence, use 1.0 as placeholder
                confidence = 1.0
                
                # Filter out very short or nonsensical results
                if text and len(text.strip()) > 0:
                    extracted_data.append((text, confidence))
                    logger.debug(f"Recognized: {text}")
            except Exception as e:
                logger.warning(f"Failed to recognize text in box: {e}")
                continue
        
        return extracted_data

    def predict(self, input_data):
        if isinstance(input_data, (Image.Image, np.ndarray)):
            return self.extract_text(input_data)
        else:
            raise ValueError("Input data must be a PIL Image or numpy array.")

# Singleton instance
ocr_service = OCRService()
