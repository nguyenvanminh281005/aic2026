import torch
from PIL import Image
import numpy as np
import sys
from pathlib import Path
from loguru import logger

# Add project root to sys.path
sys.path.append(str(Path(__file__).parent.parent.parent))

from backend.app.services.ai.siglip import siglip_service
from backend.app.services.ai.beit3 import beit3_service

def test_models():
    # Create a dummy image (384x384 is good for SigLIP)
    dummy_image = Image.fromarray(np.uint8(np.random.rand(384, 384, 3) * 255))
    
    logger.info("--- Testing SigLIP ---")
    try:
        siglip_service.load_model()
        img_emb = siglip_service.get_image_embedding(dummy_image)
        logger.info(f"SigLIP Image Embedding Shape: {img_emb.shape}")
        
        text_emb = siglip_service.get_text_embedding("a photo of a cat")
        logger.info(f"SigLIP Text Embedding Shape: {text_emb.shape}")
        
        # Check normalization
        img_norm = np.linalg.norm(img_emb)
        text_norm = np.linalg.norm(text_emb)
        logger.info(f"SigLIP Image Norm: {img_norm:.4f}, Text Norm: {text_norm:.4f}")
        
    except Exception as e:
        logger.exception(f"SigLIP Test Failed: {e}")

    logger.info("--- Testing BEiT-3 ---")
    try:
        beit3_service.load_model()
        caption = beit3_service.generate_caption(dummy_image)
        logger.info(f"BEiT-3 Generated Caption: {caption}")
    except Exception as e:
        logger.error(f"BEiT-3 Test Failed: {e}")

if __name__ == "__main__":
    test_models()
