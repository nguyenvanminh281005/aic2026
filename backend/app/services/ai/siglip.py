import logging
# Suppress Hugging Face configuration warnings about token IDs (e.g. bos_token_id/eos_token_id out of vocabulary)
logging.getLogger("transformers.configuration_utils").setLevel(logging.ERROR)

import torch
import numpy as np
from PIL import Image
from transformers import AutoModel, AutoProcessor
from backend.app.services.ai.base import BaseAIModel
from loguru import logger


class SigLIPService(BaseAIModel):
    def __init__(self, model_name: str = "google/siglip2-so400m-patch14-384"):
        super().__init__()
        self.model_name = model_name
        self.processor = None
        self.batch_size = 32  # Chunk size to prevent OOM

    def load_model(self):
        """Load SigLIP2 model and processor once."""
        if not self.is_loaded:
            logger.info(f"Loading SigLIP2 model: {self.model_name} (device_map=auto)")
            self.processor = AutoProcessor.from_pretrained(self.model_name, backend="torchvision")
            self._model = AutoModel.from_pretrained(
                self.model_name, 
                device_map="auto",
                torch_dtype=torch.float16
            ).eval()
            logger.info("SigLIP2 model loaded successfully.")

    def get_image_embedding(self, image: Image.Image):
        """Generate normalized embedding for a single PIL image."""
        self.check_loaded()
        inputs = self.processor(images=image, return_tensors="pt").to(self._model.device)
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(self._model.dtype)
            
        with torch.inference_mode():
            image_features = self._model.get_image_features(**inputs)
            
        if not isinstance(image_features, torch.Tensor):
            image_features = getattr(image_features, "image_embeds", getattr(image_features, "pooler_output", image_features[0]))
            
        image_features = image_features / image_features.norm(p=2, dim=-1, keepdim=True)
        return image_features.float().cpu().numpy().flatten()

    def get_image_embeddings_batch(self, images: list):
        """
        Generate normalized embeddings for a batch of PIL images.
        Chunks the input internally to avoid OOM on large lists of images.

        Args:
            images: list of PIL.Image.Image objects.

        Returns:
            np.ndarray of shape (N, embedding_dim), L2-normalized.
        """
        self.check_loaded()
        all_features = []
        
        for start in range(0, len(images), self.batch_size):
            batch_images = images[start:start + self.batch_size]
            inputs = self.processor(images=batch_images, return_tensors="pt").to(self._model.device)
            
            if "pixel_values" in inputs:
                inputs["pixel_values"] = inputs["pixel_values"].to(self._model.dtype)
                
            with torch.inference_mode():
                features = self._model.get_image_features(**inputs)
                
            if not isinstance(features, torch.Tensor):
                features = getattr(features, "image_embeds", getattr(features, "pooler_output", features[0]))
                
            all_features.append(features.float().cpu().numpy())
            
        features_np = np.concatenate(all_features, axis=0)
        # L2 normalize
        norms = np.linalg.norm(features_np, axis=1, keepdims=True)
        return features_np / np.clip(norms, a_min=1e-10, a_max=None)

    def get_text_embedding(self, text: str):
        """Generate normalized embedding for a search query text."""
        self.check_loaded()
        inputs = self.processor(text=[text], padding=True, return_tensors="pt").to(self._model.device)
        
        with torch.inference_mode():
            text_features = self._model.get_text_features(**inputs)
            
        if not isinstance(text_features, torch.Tensor):
            text_features = getattr(text_features, "text_embeds", getattr(text_features, "pooler_output", text_features[0]))
            
        text_features = text_features / text_features.norm(p=2, dim=-1, keepdim=True)
        return text_features.float().cpu().numpy().flatten()

    def get_text_embeddings_batch(self, texts: list):
        """
        Generate normalized embeddings for a batch of text strings.

        Args:
            texts: list of str.

        Returns:
            np.ndarray of shape (N, embedding_dim), L2-normalized.
        """
        self.check_loaded()
        all_features = []
        
        for start in range(0, len(texts), self.batch_size):
            batch_texts = texts[start:start + self.batch_size]
            inputs = self.processor(text=batch_texts, padding=True, return_tensors="pt").to(self._model.device)
            
            with torch.inference_mode():
                features = self._model.get_text_features(**inputs)
                
            if not isinstance(features, torch.Tensor):
                features = getattr(features, "text_embeds", getattr(features, "pooler_output", features[0]))
                
            all_features.append(features.float().cpu().numpy())
            
        features_np = np.concatenate(all_features, axis=0)
        # L2 normalize
        norms = np.linalg.norm(features_np, axis=1, keepdims=True)
        return features_np / np.clip(norms, a_min=1e-10, a_max=None)

    def predict(self, input_data):
        if isinstance(input_data, str):
            return self.get_text_embedding(input_data)
        elif isinstance(input_data, Image.Image):
            return self.get_image_embedding(input_data)
        else:
            raise ValueError("Input data must be either a string (text) or a PIL Image.")


# Singleton instance
siglip_service = SigLIPService()