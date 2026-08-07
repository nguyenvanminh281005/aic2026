import logging
# Suppress Hugging Face configuration warnings about token IDs (e.g. bos_token_id/eos_token_id out of vocabulary)
logging.getLogger("transformers.configuration_utils").setLevel(logging.ERROR)

import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor
from backend.app.services.ai.base import BaseAIModel
from loguru import logger


class SigLIPService(BaseAIModel):
    def __init__(self, model_name: str = "google/siglip2-so400m-patch14-384"):
        super().__init__()
        self.model_name = model_name
        self.processor = None

    def load_model(self):
        """Load SigLIP2 model and processor once."""
        if not self.is_loaded:
            logger.info(f"Loading SigLIP2 model: {self.model_name} (device_map=auto)")
            self.processor = AutoProcessor.from_pretrained(self.model_name)
            self._model = AutoModel.from_pretrained(
                self.model_name, device_map="auto"
            ).eval()
            logger.info("SigLIP2 model loaded successfully.")

    def get_image_embedding(self, image: Image.Image):
        """Generate normalized embedding for a single PIL image."""
        self.check_loaded()
        inputs = self.processor(images=image, return_tensors="pt").to(self._model.device)
        with torch.no_grad():
            image_features = self._model.get_image_features(**inputs)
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
        inputs = self.processor(images=images, return_tensors="pt").to(self._model.device)
        with torch.no_grad():
            features = self._model.get_image_features(**inputs)
        features = features / features.norm(p=2, dim=-1, keepdim=True)
        return features.cpu().numpy()  # (N, dim)

    def get_text_embedding(self, text: str):
        """Generate normalized embedding for a search query text."""
        self.check_loaded()
        # NOTE: lowercasing and padding/truncation to length 64 are applied
        # automatically by the processor pipeline (SigLIP2 convention).
        inputs = self.processor(text=[text], return_tensors="pt").to(self._model.device)
        with torch.no_grad():
            text_features = self._model.get_text_features(**inputs)
        text_features = text_features / text_features.norm(p=2, dim=-1, keepdim=True)
        return text_features.cpu().numpy().flatten()

    def get_text_embeddings_batch(self, texts: list):
        """
        Generate normalized embeddings for a batch of text strings.

        Args:
            texts: list of str.

        Returns:
            np.ndarray of shape (N, embedding_dim), L2-normalized.
        """
        self.check_loaded()
        import numpy as np
        inputs = self.processor(text=texts, return_tensors="pt").to(self._model.device)
        with torch.no_grad():
            text_features = self._model.get_text_features(**inputs)
        text_features = text_features / text_features.norm(p=2, dim=-1, keepdim=True)
        return text_features.cpu().numpy()  # (N, dim)

    def predict(self, input_data):
        if isinstance(input_data, str):
            return self.get_text_embedding(input_data)
        elif isinstance(input_data, Image.Image):
            return self.get_image_embedding(input_data)
        else:
            raise ValueError("Input data must be either a string (text) or a PIL Image.")


# Singleton instance
siglip_service = SigLIPService()