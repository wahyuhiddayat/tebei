import logging
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from PIL import Image

from app.core.config import Settings
from app.core.pipeline_config import PipelineConfig
from app.services.caption_store import CaptionStore
from app.services.image_encoder import ImageEncoder
from app.services.image_index import Hits, ImageIndex
from app.services.query_preparation import create_gemini_describer, translate_to_english
from app.services.ranking import fuse_rankings, refine_with_feedback
from app.services.reranker import Reranker

logger = logging.getLogger(__name__)

# Each retriever returns this many times the requested results, for fusion and reranking.
CANDIDATE_FACTOR = 3
# Below this score no caption answers the query, so the fused order is kept.
MIN_RERANKER_SCORE = 0.1


@dataclass
class SearchPipeline:
    """Finds photos for a text or a photo with the components in ``config``.

    Attributes:
        config: which components are active.
        captions: photo captions and their BM25 index.
        encoder, index: the image model and its photo embeddings, if one is active.
        reranker: the cross-encoder, if it is active.
        translate: turns a query into English.
        describe: writes extra photo descriptions for a query.
    """

    config: PipelineConfig
    captions: CaptionStore
    encoder: ImageEncoder | None = None
    index: ImageIndex | None = None
    reranker: Reranker | None = None
    translate: Callable[[str], str] | None = None
    describe: Callable[[str], list[str]] | None = None

    def search_text(self, query: str, top_k: int = 12) -> Hits:
        """Return the photos that best match a text, best first."""
        if self.translate:
            query = self.translate(query)
        depth = top_k * CANDIDATE_FACTOR
        rankings = []
        if self.config.image_model:
            rankings.append(self._search_embedding(self._embed_query(query), depth))
        if self.config.bm25:
            rankings.append(self.captions.search(query, depth))
        candidates = fuse_rankings(rankings)
        if self.config.reranker:
            reranked = self.reranker.rerank(query, candidates, self.captions.captions)
            if reranked and reranked[0][1] >= MIN_RERANKER_SCORE:
                candidates = reranked
        return candidates[:top_k]

    def search_image(self, photo: Image.Image, top_k: int = 12) -> Hits:
        """Return the photos that look most like ``photo``, best first."""
        return self._search_embedding(self.encoder.encode_images([photo]), top_k)

    def _embed_query(self, query: str) -> np.ndarray:
        """Embed a query, averaged with its generated descriptions if there are any."""
        descriptions = self.describe(query) if self.describe else []
        embeddings = self.encoder.encode_texts([query, *descriptions])
        mean = embeddings.mean(axis=0, keepdims=True)
        return mean / np.linalg.norm(mean)

    def _search_embedding(self, embedding: np.ndarray, limit: int) -> Hits:
        """Search the image index, after Rocchio feedback if it is active."""
        if self.config.rocchio:
            embedding = refine_with_feedback(embedding, self.index)
        return self.index.search(embedding, limit)


def load_pipeline(config: PipelineConfig, settings: Settings) -> SearchPipeline:
    """Load the models and indexes that ``config`` needs."""
    logger.info("Loading pipeline %s on %s", config.name, settings.DEVICE)
    pipeline = SearchPipeline(config, CaptionStore(settings.CAPTIONS_FILE))
    if config.image_model:
        pipeline.index = ImageIndex.load(settings.INDEX_DIR, config.image_model)
        pipeline.encoder = ImageEncoder(config.image_model, settings.DEVICE)
        logger.info("Image index has %d photos", len(pipeline.index))
    if config.reranker:
        pipeline.reranker = Reranker(settings.DEVICE)
    return pipeline


def load_app_pipeline(settings: Settings) -> SearchPipeline:
    """Load the pipeline of the web app, with translation and query expansion."""
    pipeline = load_pipeline(PipelineConfig(), settings)
    pipeline.translate = translate_to_english
    if settings.GEMINI_API_KEY:
        pipeline.describe = create_gemini_describer(settings.GEMINI_API_KEY)
    return pipeline
