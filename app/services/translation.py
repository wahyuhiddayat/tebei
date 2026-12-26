import re
import threading
from collections import Counter
from collections.abc import Iterable

import torch
from transformers import MarianMTModel, MarianTokenizer

TRANSLATION_MODEL = "Helsinki-NLP/opus-mt-id-en"
# The repository's conversion to safetensors. Its main branch only has the older
# format, which transformers refuses to open with this version of torch.
TRANSLATION_REVISION = "947e42c797c1b1b9bb4fdaae981fa68d1adcf80b"
MAX_NEW_TOKENS = 96

# Rarer caption words are often typos or names, which say nothing about the language.
MIN_CAPTIONS_PER_WORD = 5
MIN_ENGLISH_SHARE = 0.6


def _words(text: str) -> list[str]:
    """Split text into lowercase words without digits and punctuation."""
    return re.findall(r"[^\W\d_]+", text.lower())


class EnglishDetector:
    """Recognises English queries by the words of the English photo captions."""

    def __init__(self, captions: Iterable[str]):
        counts = Counter(word for caption in captions for word in set(_words(caption)))
        self._english = {word for word, n in counts.items() if n >= MIN_CAPTIONS_PER_WORD}

    def is_english(self, query: str) -> bool:
        """Return whether most words of a query are common caption words.

        Queries without words count as English, because nothing can be translated.
        """
        words = _words(query)
        known = sum(word in self._english for word in words)
        return known >= MIN_ENGLISH_SHARE * len(words)


class QueryTranslator:
    """Translates Indonesian queries to English and keeps English ones as they are."""

    def __init__(self, detector: EnglishDetector, device: str = "cpu"):
        self._detector = detector
        self._device = device
        source = {"revision": TRANSLATION_REVISION}
        self._tokenizer = MarianTokenizer.from_pretrained(TRANSLATION_MODEL, **source)
        model = MarianMTModel.from_pretrained(TRANSLATION_MODEL, use_safetensors=True, **source)
        self._model = model.to(device).eval()
        # Requests run in several threads, and the tokenizer cannot be shared.
        self._lock = threading.Lock()

    def to_english(self, query: str) -> str:
        """Return the query in English."""
        if self._detector.is_english(query):
            return query
        with self._lock, torch.inference_mode():
            tokens = self._tokenizer(query, return_tensors="pt", truncation=True)
            generated = self._model.generate(
                **tokens.to(self._device), max_new_tokens=MAX_NEW_TOKENS
            )
            return self._tokenizer.decode(generated[0], skip_special_tokens=True)
