"""Vietnamese typed without accents: recognise it, and put the accents back before translating.

"mua lan tren cot" has no Vietnamese letters, so it used to be searched as if it were English:
on data_aic/benchmarks Recall@10 fell from 0.90 to 0.22. Restoring the accents brings it to 0.83.
"""

import re
import unicodedata
from collections import OrderedDict
from dataclasses import dataclass

from loguru import logger

from backend.app.core.config import settings
from backend.app.services.lazy_model import LazyModel
from backend.app.services.translation import is_vietnamese

MAX_TOKENS = 256
CACHE_SIZE = 1024
# Shorter prompts are too ambiguous to rewrite ("hot pot", "ban"): they only get suggestions.
MIN_WORDS_TO_REWRITE = 5
MAX_SUGGESTIONS = 3
MIN_SYLLABLE_SHARE = 0.8

# Shape of a Vietnamese syllable once its accents are gone.
SYLLABLE = re.compile(
    r"(ngh|ng|gh|gi|kh|nh|ph|qu|th|tr|ch|[bcdghklmnpqrstvx])?"
    r"(uye|uya|oai|oay|oeo|uoi|uou|ieu|yeu|uay|uyu|[aeiouy]{1,2})"
    r"(ng|nh|ch|[cmnpt])?"
)
# English words that also have that shape but are rare as unaccented Vietnamese.
ENGLISH_WORDS = frozenset("a at is it he his him of on or and with two men women her are for from by sea".split())
# "Chau A", "Dong Nam A": here "a" is Á, Asia.
BEFORE_ASIA = frozenset(("chau", "nam", "dong", "bac", "tay", "trung"))


def fold(text: str) -> str:
    """Lower case without accents: "Đèn đỏ" → "den do"."""
    text = unicodedata.normalize("NFD", text.lower().replace("đ", "d"))
    return "".join(character for character in text if not unicodedata.combining(character))


def looks_unaccented_vietnamese(text: str) -> bool:
    if is_vietnamese(text):
        return False
    words = re.findall(r"[^\W\d_]+", text.lower())
    if not words:
        return False
    for previous, word in zip(["", *words], words):
        if word in ENGLISH_WORDS and not (word == "a" and previous in BEFORE_ASIA):
            return False
    return sum(bool(SYLLABLE.fullmatch(word)) for word in words) / len(words) >= MIN_SYLLABLE_SHARE


@dataclass(frozen=True)
class Reading:
    """How a prompt was understood. `text` is what gets searched."""

    text: str
    restored: bool = False
    suggestions: tuple[str, ...] = ()


class DiacriticRestorer(LazyModel):
    """ViT5-base fine-tuned to add accents to unaccented Vietnamese."""

    name = "diacritics"

    def __init__(self, model_name: str):
        super().__init__()
        self.model_name = model_name
        self._model = None
        self._tokenizer = None
        self._cache: OrderedDict[str, list[str]] = OrderedDict()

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
            # Built from tokenizer.json for the same reason as in translation.py.
            self._tokenizer = PreTrainedTokenizerFast(
                tokenizer_file=hf_hub_download(self.model_name, "tokenizer.json"),
                pad_token="<pad>",
                eos_token="</s>",
                unk_token="<unk>",
            )
        model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name, dtype=dtype, use_safetensors=True)
        self._model = model.eval().to(self.device)

    def _unload(self) -> None:
        self._model = None

    def restore(self, text: str, count: int = 1) -> list[str]:
        """The `count` most likely readings of `text`, best first; empty when there is nothing to add."""
        key = f"{count}:{text}"
        with self._lock:
            if key not in self._cache:
                self._cache[key] = self._distinct(text, self._generate(text, count))[:count]
                while len(self._cache) > CACHE_SIZE:
                    self._cache.popitem(last=False)
            return self._cache[key]

    @staticmethod
    def _distinct(text: str, readings: list[str]) -> list[str]:
        """Drops repeats and readings that changed a letter: the model may only add accents."""
        letters = re.findall(r"\w+", fold(text))
        seen = {text.lower()}
        distinct = []
        for reading in readings:
            if reading.lower() not in seen and re.findall(r"\w+", fold(reading)) == letters:
                seen.add(reading.lower())
                distinct.append(reading)
        return distinct

    def _generate(self, text: str, count: int) -> list[str]:
        import torch

        with self.using(), torch.inference_mode():
            inputs = self._tokenizer(text, return_tensors="pt", truncation=True, max_length=MAX_TOKENS).to(self.device)
            inputs.pop("token_type_ids", None)
            # A single reading is decoded greedily, which is how it was measured; alternatives need beams.
            beams = {"num_beams": 8, "num_return_sequences": 6} if count > 1 else {}
            output = self._model.generate(**inputs, max_new_tokens=MAX_TOKENS, **beams)
        return [reading.strip() for reading in self._tokenizer.batch_decode(output, skip_special_tokens=True)]


class PromptReader:
    """Decides what a prompt means before it is encoded."""

    def __init__(self, restorer: DiacriticRestorer | None):
        self.restorer = restorer

    def read(self, text: str, as_typed: bool = False) -> Reading:
        if as_typed or self.restorer is None or not looks_unaccented_vietnamese(text):
            return Reading(text)
        rewrite = len(text.split()) >= MIN_WORDS_TO_REWRITE
        try:
            readings = self.restorer.restore(text, 1 if rewrite else MAX_SUGGESTIONS)
        except Exception as exc:  # e.g. weights not downloaded, GPU full: searching as typed still works
            logger.error(f"Restoring accents failed: {exc}")
            return Reading(text)
        if not rewrite:
            return Reading(text, suggestions=tuple(readings))
        return Reading(readings[0], restored=True) if readings else Reading(text)


restorer = DiacriticRestorer(settings.DIACRITIC_MODEL) if settings.RESTORE_DIACRITICS else None
prompt_reader = PromptReader(restorer)
