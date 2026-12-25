import threading

import numpy as np
from sentence_transformers import CrossEncoder

from app.services.image_index import Hits

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L6-v2"
MODEL_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"


class Reranker:
    """Cross-encoder that scores how well the captions of a photo answer a query.

    Uses ``ms-marco-MiniLM-L6-v2``, a small model fine-tuned for passage
    re-ranking on MS MARCO.
    """

    def __init__(self, device: str = "cpu"):
        self._model = CrossEncoder(MODEL_NAME, revision=MODEL_REVISION, device=device)
        # Requests run in several threads, and the tokenizer cannot be shared.
        self._lock = threading.Lock()

    def rerank(self, query: str, candidates: Hits, captions: dict[str, list[str]]) -> Hits:
        """Reorder candidates by the relevance of their joined captions.

        Returns:
            All candidates with scores between 0 and 1, best first.
        """
        if not candidates:
            return []
        image_ids = [image_id for image_id, _ in candidates]
        pairs = [(query, " ".join(captions.get(image_id, []))) for image_id in image_ids]
        with self._lock:
            logits = self._model.predict(pairs)
        # The model returns raw logits, so the sigmoid is applied here.
        scores = (1 / (1 + np.exp(-logits))).tolist()
        return sorted(zip(image_ids, scores), key=lambda hit: hit[1], reverse=True)
