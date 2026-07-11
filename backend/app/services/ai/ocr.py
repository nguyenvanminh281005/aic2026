import os
# Suppress NotImplementedError for oneDNN/MKLDNN in PaddlePaddle new executor
os.environ['PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT'] = '0'

from typing import List, Tuple, Union
import numpy as np
from PIL import Image
from paddleocr import PaddleOCR
from backend.app.services.ai.base import BaseAIModel
from loguru import logger

class OCRService(BaseAIModel):
    def __init__(self, lang: str = 'vi', use_angle_cls: bool = True):
        super().__init__()
        self.lang = lang
        self.use_angle_cls = use_angle_cls

    def load_model(self):
        """Load PaddleOCR detector and recognizer with Vietnamese language support."""
        if not self.is_loaded:
            logger.info(f"Loading PaddleOCR with lang={self.lang} on {self.device}")
            try:
                self._model = PaddleOCR(
                    use_angle_cls=self.use_angle_cls, 
                    lang=self.lang
                )
                logger.info(f"PaddleOCR loaded successfully on {self.device}.")
            except Exception as e:
                logger.error(f"Failed to load PaddleOCR model: {e}")
                raise e

    def _sort_lines(self, lines_data: List[Tuple[List, str, float]]) -> List[Tuple[List, str, float]]:
        """
        Sort detected lines (box, text, confidence) from top-to-bottom, left-to-right for natural reading order.
        Groups boxes into lines based on vertical overlap, then sorts each line horizontally.
        """
        if not lines_data:
            return []
        
        # Sort by y_min first to facilitate line grouping
        lines_data = sorted(lines_data, key=lambda x: np.min(np.array(x[0])[:, 1]))
        
        sorted_lines = []
        current_line = [lines_data[0]]
        
        for i in range(1, len(lines_data)):
            item = lines_data[i]
            box = item[0]
            prev_box = current_line[-1][0]
            
            # Calculate vertical positions
            y1_min, y1_max = np.min(np.array(prev_box)[:, 1]), np.max(np.array(prev_box)[:, 1])
            y2_min, y2_max = np.min(np.array(box)[:, 1]), np.max(np.array(box)[:, 1])
            
            # Calculate vertical overlap
            overlap = max(0, min(y1_max, y2_max) - max(y1_min, y2_min))
            h1, h2 = y1_max - y1_min, y2_max - y2_min
            
            # If vertical overlap is significant, they are on the same line
            if overlap > min(h1, h2) * 0.5:
                current_line.append(item)
            else:
                # Sort current line by x_min (left to right)
                current_line.sort(key=lambda x: np.min(np.array(x[0])[:, 0]))
                sorted_lines.extend(current_line)
                current_line = [item]
        
        # Don't forget the last line
        if current_line:
            current_line.sort(key=lambda x: np.min(np.array(x[0])[:, 0]))
            sorted_lines.extend(current_line)
        
        return sorted_lines

    def extract_text(self, image: Union[Image.Image, np.ndarray]) -> List[Tuple[str, float]]:
        """
        Extract text from an image using PaddleOCR with Vietnamese language support.
        
        Returns a list of tuples: (text_content, confidence_score)
        """
        self.check_loaded()
        
        # Convert to numpy array and ensure 3-channel RGB
        if isinstance(image, Image.Image):
            img_np = np.array(image.convert('RGB'))
        elif isinstance(image, np.ndarray):
            if len(image.shape) == 2:
                img_np = np.stack([image]*3, axis=-1)
            elif len(image.shape) == 3 and image.shape[2] == 4:
                img_np = image[:, :, :3]
            else:
                img_np = image
        else:
            raise ValueError("Input must be PIL Image or numpy array")
        
        logger.debug("Running PaddleOCR detection and recognition...")
        
        try:
            dt_result = self._model.ocr(img_np)
        except Exception as e:
            logger.error(f"PaddleOCR failed: {e}")
            return []
        
        # Extract lines: (box, text, confidence)
        lines_data = []
        if isinstance(dt_result, list) and len(dt_result) > 0 and dt_result[0] is not None:
            res_dict = dt_result[0]
            if isinstance(res_dict, dict):
                rec_texts = res_dict.get('rec_texts', [])
                rec_scores = res_dict.get('rec_scores', [])
                dt_polys = res_dict.get('dt_polys') or res_dict.get('dt_boxes') or []
                
                # Match them up by index
                for i in range(min(len(rec_texts), len(dt_polys))):
                    box = dt_polys[i]
                    text = rec_texts[i]
                    confidence = rec_scores[i] if i < len(rec_scores) else 1.0
                    if text and len(text.strip()) > 0:
                        lines_data.append((box, text, confidence))
            elif isinstance(res_dict, list):
                # Fallback to standard list of lists format if returned
                for line in res_dict:
                    box = line[0]
                    text, confidence = line[1]
                    if text and len(text.strip()) > 0:
                        lines_data.append((box, text, confidence))
        
        if not lines_data:
            logger.info("No text detected in image")
            return []
        
        logger.debug(f"Detected {len(lines_data)} text regions")
        
        # Sort detected text regions in reading order
        sorted_lines = self._sort_lines(lines_data)
        
        # Return only (text, confidence) tuples
        return [(text, confidence) for _, text, confidence in sorted_lines]

    def predict(self, input_data):
        if isinstance(input_data, (Image.Image, np.ndarray)):
            return self.extract_text(input_data)
        else:
            raise ValueError("Input data must be a PIL Image or numpy array.")

# Singleton instance
ocr_service = OCRService()
