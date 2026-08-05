import logging
# Suppress Hugging Face configuration warnings about token IDs (e.g. bos_token_id/eos_token_id out of vocabulary)
logging.getLogger("transformers.configuration_utils").setLevel(logging.ERROR)

import torch
from PIL import Image
from transformers import SiglipModel, SiglipImageProcessor, SiglipTokenizer
from backend.app.services.ai.base import BaseAIModel
from loguru import logger

class SigLIPService(BaseAIModel):
    def __init__(self, model_name: str = "google/siglip-so400m-patch14-384"):
        super().__init__()
        self.model_name = model_name
        self.image_processor = None
        self.tokenizer = None

    def load_model(self):
        """Load SigLIP model and processor once."""
        if not self.is_loaded:
            logger.info(f"Loading SigLIP model: {self.model_name} on {self.device}")
            # Load components separately to avoid Auto* tokenizer issues
            self.image_processor = SiglipImageProcessor.from_pretrained(self.model_name)
            self.tokenizer = SiglipTokenizer.from_pretrained(self.model_name)
            self._model = SiglipModel.from_pretrained(self.model_name).to(self.device)
            self._model.eval()
            logger.info("SigLIP model loaded successfully.")

    def get_image_embedding(self, image: Image.Image):
        """Generate normalized embedding for a single PIL image."""
        self.check_loaded()
        inputs = self.image_processor(images=image, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self._model.get_image_features(**inputs)
            image_features = outputs.pooler_output if hasattr(outputs, "pooler_output") else outputs
        image_features = image_features / image_features.norm(p=2, dim=-1, keepdim=True)
        return image_features.cpu().numpy().flatten()

    def get_image_embeddings_batch(self, images: list):
        """
        Generate normalized embeddings for a batch of PIL images in a single GPU call.

        Args:
            images: list of PIL.Image.Image objects.

        Returns:
            np.ndarray of shape (N, embedding_dim), L2-normalized.
        """
        self.check_loaded()
        import numpy as np
        inputs = self.image_processor(images=images, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self._model.get_image_features(**inputs)
            features = outputs.pooler_output if hasattr(outputs, "pooler_output") else outputs
        features = features / features.norm(p=2, dim=-1, keepdim=True)
        return features.cpu().numpy()  # (N, dim)

    def get_text_embedding(self, text: str):
        """Generate embedding for a search query text."""
        self.check_loaded()

        inputs = self.tokenizer(text=[text], padding="max_length", return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self._model.get_text_features(**inputs)
            text_features = outputs.pooler_output if hasattr(outputs, "pooler_output") else outputs
        
        # Normalize embedding
        text_features = text_features / text_features.norm(p=2, dim=-1, keepdim=True)
        return text_features.cpu().numpy().flatten()

    def predict(self, input_data):
        if isinstance(input_data, str):
            return self.get_text_embedding(input_data)
        elif isinstance(input_data, Image.Image):
            return self.get_image_embedding(input_data)
        else:
            raise ValueError("Input data must be either a string (text) or a PIL Image.")

# Singleton instance
siglip_service = SigLIPService()