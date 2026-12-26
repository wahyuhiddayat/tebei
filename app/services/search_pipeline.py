import itertools
import logging
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from PIL import Image
from qdrant_client import QdrantClient

from app.core.config import Settings
from app.services.caption_store import CaptionStore
from app.services.image_encoder import ImageEncoder
from app.services.image_index import ImageIndex
from app.services.photo_store import LocalPhotoStore, PhotoMatch, PhotoStore
from app.services.qdrant_store import QdrantPhotoStore
from app.services.query_expansion import create_gemini_describer
from app.services.translation import EnglishDetector, QueryTranslator

QUERY_CACHE_SIZE = 4096  # about 3 KB each

logger = logging.getLogger(__name__)


@dataclass
class SearchPipeline:
    """Finds photos for a text or a photo by the similarity of their embeddings.

    Attributes:
        encoder: the model that embeds photos and texts into one space.
        store: the embeddings and captions of all photos.
        translate: turns a query into English.
        describe: writes extra photo descriptions for a query, if it is set.
    """

    encoder: ImageEncoder
    store: PhotoStore
    translate: Callable[[str], str]
    describe: Callable[[str], list[str]] | None = None

    def __post_init__(self):
        """Remember the embeddings and translations of recent queries."""
        # The models take most of the time of a search, and popular queries repeat.
        self._embed_texts = lru_cache(QUERY_CACHE_SIZE)(self._embed_texts)
        self._to_english = lru_cache(QUERY_CACHE_SIZE)(lambda query: self.translate(query))

    def search_text(self, query: str, top_k: int = 12) -> list[PhotoMatch]:
        """Return the photos that best match a text, best first."""
        english = self._to_english(query.strip())
        descriptions = self.describe(english) if self.describe else []
        return self.store.search(self._embed_texts((english, *descriptions)), top_k)

    def search_image(self, photo: Image.Image, top_k: int = 12) -> list[PhotoMatch]:
        """Return the photos that look most like ``photo``, best first."""
        return self.store.search(self.encoder.encode_images([photo]), top_k)

    def _embed_texts(self, texts: tuple[str, ...]) -> np.ndarray:
        """Return the unit vector in the middle of all texts."""
        mean = self.encoder.encode_texts(list(texts)).mean(axis=0, keepdims=True)
        return mean / np.linalg.norm(mean)


def open_photo_store(settings: Settings, captions: CaptionStore) -> PhotoStore:
    """Connect to Qdrant if it has an address, and otherwise load the local index."""
    if settings.QDRANT_URL:
        logger.info("Searching photos in Qdrant")
        return QdrantPhotoStore(QdrantClient(settings.QDRANT_URL, timeout=10), settings.EXACT_SEARCH)
    index = ImageIndex.load(settings.INDEX_DIR)
    logger.info("Local image index has %d photos", len(index))
    return LocalPhotoStore(index, captions)


def load_pipeline(settings: Settings, captions: CaptionStore) -> SearchPipeline:
    """Load the models and open the photo store. Gemini needs an API key."""
    store = open_photo_store(settings, captions)
    logger.info("Loading models on %s", settings.DEVICE)
    detector = EnglishDetector(itertools.chain.from_iterable(captions.captions.values()))
    return SearchPipeline(
        encoder=ImageEncoder(settings.DEVICE),
        store=store,
        translate=QueryTranslator(detector, settings.DEVICE).to_english,
        describe=(
            create_gemini_describer(settings.GEMINI_API_KEY) if settings.GEMINI_API_KEY else None
        ),
    )
