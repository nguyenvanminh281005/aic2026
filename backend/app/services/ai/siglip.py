import gc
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
    def __init__(
        self,
        model_name: str = "google/siglip2-so400m-patch14-384",
        device: str | None = None,
        batch_size: int = 16,
    ):
        super().__init__()
        self.model_name = model_name
        if device is not None:
            self.device = device
        self.processor = None
        self.batch_size = batch_size

    def _model_dtype(self):
        if not self.device.startswith("cuda"):
            return torch.float32
        device_index = torch.device(self.device).index or 0
        major, _ = torch.cuda.get_device_capability(device_index)
        return torch.bfloat16 if major >= 8 else torch.float16

    def load_model(self):
        """Load SigLIP2 model and processor once."""
        if not self.is_loaded:
            dtype = self._model_dtype()
            logger.info(
                f"Loading SigLIP2 model: {self.model_name} "
                f"on {self.device} ({dtype})"
            )
            try:
                self.processor = AutoProcessor.from_pretrained(
                    self.model_name,
                    backend="torchvision",
                )
                logger.info("SigLIP2 image processor backend: torchvision")
            except (TypeError, ValueError) as exc:
                logger.warning(
                    f"Torchvision processor unavailable ({exc!r}); "
                    "falling back to the default image processor"
                )
                self.processor = AutoProcessor.from_pretrained(self.model_name)
            self._model = AutoModel.from_pretrained(
                self.model_name,
                dtype=dtype,
            ).eval().to(self.device)
            logger.info("SigLIP2 model loaded successfully.")

    def unload_model(self):
        """Release model memory so another large model can use the GPU."""
        self._model = None
        self.processor = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @staticmethod
    def _extract_pooled_features(output, source: str) -> torch.Tensor:
        """Handle Tensor outputs from Transformers v4 and pooled outputs from v5."""
        features = output if torch.is_tensor(output) else getattr(
            output,
            "pooler_output",
            None,
        )
        if not torch.is_tensor(features):
            raise TypeError(
                f"{source} did not return pooled Tensor features; "
                f"got {type(output).__name__}"
            )
        if features.ndim != 2:
            raise ValueError(
                f"{source} returned shape {tuple(features.shape)}; "
                "expected [batch, dim]"
            )
        return features

    def get_image_embedding(self, image: Image.Image):
        """Generate normalized embedding for a single PIL image."""
        self.check_loaded()
        inputs = self._prepare_image_inputs([image])
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(self._model.dtype)
            
        with torch.inference_mode():
            image_features = self._model.get_image_features(**inputs)
        image_features = self._extract_pooled_features(
            image_features,
            "SigLIP2 image encoder",
        )
            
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
            inputs = self._prepare_image_inputs(batch_images)
            
            if "pixel_values" in inputs:
                inputs["pixel_values"] = inputs["pixel_values"].to(self._model.dtype)
                
            with torch.inference_mode():
                features = self._model.get_image_features(**inputs)
            features = self._extract_pooled_features(
                features,
                "SigLIP2 image encoder",
            )
                
            all_features.append(features.float().cpu().numpy())
            
        features_np = np.concatenate(all_features, axis=0)
        # L2 normalize
        norms = np.linalg.norm(features_np, axis=1, keepdims=True)
        return features_np / np.clip(norms, a_min=1e-10, a_max=None)

    def _prepare_image_inputs(self, images: list):
        try:
            inputs = self.processor(
                images=images,
                return_tensors="pt",
                device=self.device,
            )
        except (TypeError, ValueError):
            inputs = self.processor(images=images, return_tensors="pt")
        return inputs.to(self.device)

    def get_text_embedding(self, text: str):
        """Generate normalized embedding for a search query text."""
        self.check_loaded()
        
        # Match SigLIP training-time contract
        formatted_text = f"This is a photo of {text}."
        
        inputs = self.processor(
            text=[formatted_text],
            padding='max_length',
            truncation=True,
            max_length=64,
            return_tensors="pt",
        ).to(self.device)
        
        with torch.inference_mode():
            text_features = self._model.get_text_features(**inputs)
        text_features = self._extract_pooled_features(
            text_features,
            "SigLIP2 text encoder",
        )
            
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
            formatted_texts = [f"This is a photo of {t}." for t in batch_texts]
            
            inputs = self.processor(
                text=formatted_texts,
                padding='max_length',
                truncation=True,
                max_length=64,
                return_tensors="pt",
            ).to(self.device)
            
            with torch.inference_mode():
                features = self._model.get_text_features(**inputs)
            features = self._extract_pooled_features(
                features,
                "SigLIP2 text encoder",
            )
                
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
