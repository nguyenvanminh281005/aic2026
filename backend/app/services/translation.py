"""Vietnamese → English prompt translation, and the text encoder that uses it.

SigLIP2 reads Vietnamese, but much worse than English: on data_aic/benchmarks the same
descriptions score Recall@1 0.35 in Vietnamese and 0.55 in English. Translating with
envit5 and mixing the two embeddings (0.7 translation, 0.3 original) gives 0.47.
"""

import re
from collections import OrderedDict
from collections.abc import Sequence

import numpy as np
from loguru import logger

from backend.app.core.config import settings
from backend.app.services.embedding import embedder as default_embedder
from backend.app.services.lazy_model import LazyModel

# Letters that only Vietnamese uses among the languages a user is likely to type.
VIETNAMESE_LETTERS = re.compile(
    "[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]", re.IGNORECASE
)
MAX_TOKENS = 128
CACHE_SIZE = 1024


def is_vietnamese(text: str) -> bool:
    return bool(VIETNAMESE_LETTERS.search(text))


class Translator(LazyModel):
    """envit5 (T5-base) translating with a "vi: " prefix and answering "en: ..."."""

    name = "translator"

    def __init__(self, model_name: str):
        super().__init__()
        self.model_name = model_name
        self._model = None
        self._tokenizer = None
        self._cache: OrderedDict[str, str] = OrderedDict()

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def _load(self) -> None:
        import torch
        from huggingface_hub import hf_hub_download
        from transformers import AutoModelForSeq2SeqLM, PreTrainedTokenizerFast

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        logger.info(f"Loading {self.model_name} on {self.device} ({dtype})")
        if self._tokenizer is None:
            # Built from tokenizer.json: transformers 5 cannot convert this repo's slow tokenizer.
            self._tokenizer = PreTrainedTokenizerFast(
                tokenizer_file=hf_hub_download(self.model_name, "tokenizer.json"),
                pad_token="<pad>",
                eos_token="</s>",
                unk_token="<unk>",
            )
        self._model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name, dtype=dtype).eval().to(self.device)

    def _unload(self) -> None:
        self._model = None

    def translate(self, texts: Sequence[str]) -> list[str]:
        with self._lock:
            missing = list(dict.fromkeys(text for text in texts if text not in self._cache))
            if missing:
                for text, translation in zip(missing, self._generate(missing)):
                    self._cache[text] = translation
                    logger.info(f"Translated {text!r} -> {translation!r}")
            results = [self._cache[text] for text in texts]
            while len(self._cache) > CACHE_SIZE:
                self._cache.popitem(last=False)
            return results

    def _generate(self, texts: list[str]) -> list[str]:
        import torch

        with self.using(), torch.inference_mode():
            inputs = self._tokenizer(
                [f"vi: {text}" for text in texts],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=MAX_TOKENS,
            ).to(self.device)
            inputs.pop("token_type_ids", None)
            output = self._model.generate(**inputs, max_new_tokens=MAX_TOKENS, num_beams=4)
        decoded = self._tokenizer.batch_decode(output, skip_special_tokens=True)
        return [text.strip().removeprefix("en:").strip() for text in decoded]


class QueryEncoder:
    """Text encoder for prompts: Vietnamese ones are translated and mixed with the original."""

    def __init__(self, embedder=default_embedder, translator: Translator | None = None, weight: float = 0.7):
        self.embedder = embedder
        self.translator = translator
        self.weight = weight

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        texts = list(texts)
        vectors = np.asarray(self.embedder.encode_texts(texts), dtype=np.float32)
        rows = [i for i, text in enumerate(texts) if is_vietnamese(text)] if self.translator else []
        if not rows:
            return vectors
        translated = self.embedder.encode_texts(self.translator.translate([texts[i] for i in rows]))
        mixed = self.weight * np.asarray(translated, dtype=np.float32) + (1 - self.weight) * vectors[rows]
        vectors[rows] = mixed / np.linalg.norm(mixed, axis=1, keepdims=True)
        return vectors

    def encode_images(self, images):
        return self.embedder.encode_images(images)


translator = Translator(settings.TRANSLATION_MODEL) if settings.TRANSLATE_QUERIES else None
query_encoder = QueryEncoder(default_embedder, translator, settings.TRANSLATION_WEIGHT)
