import itertools
import logging
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from PIL import Image

from app.core.config import Settings
from app.services.caption_store import CaptionStore
from app.services.image_encoder import ImageEncoder
from app.services.image_index import Hits, ImageIndex
from app.services.query_expansion import create_gemini_describer
from app.services.translation import EnglishDetector, QueryTranslator

logger = logging.getLogger(__name__)


@dataclass
class SearchPipeline:
    """Finds photos for a text or a photo by the similarity of their embeddings.

    Attributes:
        captions: the captions shown with the photos.
        encoder: the model that embeds photos and texts into one space.
        index: the embeddings of all photos.
        translate: turns a query into English.
        describe: writes extra photo descriptions for a query, if it is set.
    """

    captions: CaptionStore
    encoder: ImageEncoder
    index: ImageIndex
    translate: Callable[[str], str]
    describe: Callable[[str], list[str]] | None = None

    def search_text(self, query: str, top_k: int = 12) -> Hits:
        """Return the photos that best match a text, best first."""
        return self.index.search(self._embed_query(self.translate(query)), top_k)

    def search_image(self, photo: Image.Image, top_k: int = 12) -> Hits:
        """Return the photos that look most like ``photo``, best first."""
        return self.index.search(self.encoder.encode_images([photo]), top_k)

    def _embed_query(self, query: str) -> np.ndarray:
        """Embed a query, averaged with its generated descriptions if there are any."""
        descriptions = self.describe(query) if self.describe else []
        embeddings = self.encoder.encode_texts([query, *descriptions])
        mean = embeddings.mean(axis=0, keepdims=True)
        return mean / np.linalg.norm(mean)


def load_pipeline(settings: Settings) -> SearchPipeline:
    """Load the models, captions, and photo index. Gemini needs an API key."""
    captions = CaptionStore(settings.CAPTIONS_FILE)
    index = ImageIndex.load(settings.INDEX_DIR)
    logger.info("Image index has %d photos, loading models on %s", len(index), settings.DEVICE)
    detector = EnglishDetector(itertools.chain.from_iterable(captions.captions.values()))
    return SearchPipeline(
        captions=captions,
        encoder=ImageEncoder(settings.DEVICE),
        index=index,
        translate=QueryTranslator(detector, settings.DEVICE).to_english,
        describe=(
            create_gemini_describer(settings.GEMINI_API_KEY) if settings.GEMINI_API_KEY else None
        ),
    )
