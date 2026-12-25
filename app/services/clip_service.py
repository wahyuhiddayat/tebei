import io
import json
import os
import threading

import faiss
import numpy as np
from PIL import Image, UnidentifiedImageError

from app.core.config import settings

MODEL_NAME = "clip-ViT-B-32"


class InvalidImageError(ValueError):
    """Raised when uploaded bytes cannot be read as an image."""


def _open_image(image_bytes: bytes) -> Image.Image:
    """Decode image bytes into RGB.

    Raises:
        InvalidImageError: if the bytes are not a complete, readable image.
    """
    try:
        return Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError) as error:
        raise InvalidImageError("The file could not be read as an image") from error


class CLIPService:
    """Singleton wrapper around a CLIP model and a FAISS vector index.

    A single ``clip-ViT-B-32`` model encodes both text and images into the
    same 512-dimensional space, which halves memory usage compared to running
    separate text and image models.

    The index uses ``IndexFlatIP`` (exact inner-product search). Because all
    vectors are L2-normalised before insertion, inner product equals cosine
    similarity, giving exact nearest-neighbour results with 100 % recall.

    Requests run in several threads. The model and the index each have a lock,
    because tokenizers cannot be shared and FAISS cannot search while adding.
    """

    def __init__(self):
        self._model = None
        self._index: faiss.Index | None = None
        self._image_ids: list[str] = []
        self._model_lock = threading.RLock()
        self._index_lock = threading.RLock()

    def _load(self):
        """Lazy-initialise the CLIP model and load the FAISS index from disk.

        Subsequent calls are no-ops once the model is in memory.
        """
        with self._model_lock:
            if self._model is not None:
                return
            from sentence_transformers import SentenceTransformer

            self._load_index()
            self._model = SentenceTransformer(MODEL_NAME, device="cpu")

    def _encode(self, inputs: list) -> np.ndarray:
        """Encode texts or images into normalised float32 embeddings."""
        self._load()
        with self._model_lock:
            embeddings = self._model.encode(
                inputs, convert_to_numpy=True, normalize_embeddings=True
            )
        return np.asarray(embeddings, dtype=np.float32)

    def _load_index(self):
        """Read the FAISS index and image-ID list from disk.

        Raises:
            RuntimeError: if the saved index does not use inner product, whose
                scores would otherwise be shown as if they were similarities.
        """
        index_path = os.path.join(settings.INDEX_DIR, "image_index.faiss")
        ids_path = os.path.join(settings.INDEX_DIR, "image_ids.json")
        if os.path.exists(index_path) and os.path.exists(ids_path):
            index = faiss.read_index(index_path)
            if index.metric_type != faiss.METRIC_INNER_PRODUCT:
                raise RuntimeError(
                    f"{index_path} was built by an older version. Run scripts/build_index.py again."
                )
            self._index = index
            with open(ids_path, encoding="utf-8") as f:
                self._image_ids = json.load(f)

    def _write_index(self):
        """Persist the current FAISS index and image-ID list to disk."""
        os.makedirs(settings.INDEX_DIR, exist_ok=True)
        index_path = os.path.join(settings.INDEX_DIR, "image_index.faiss")
        ids_path = os.path.join(settings.INDEX_DIR, "image_ids.json")
        if self._index is None:
            return
        faiss.write_index(self._index, index_path)
        with open(ids_path, "w", encoding="utf-8") as f:
            json.dump(self._image_ids, f, ensure_ascii=False)

    def _new_index(self, dim: int) -> faiss.IndexFlatIP:
        """Create a new empty exact inner-product index for ``dim``-dim vectors."""
        return faiss.IndexFlatIP(dim)

    def is_ready(self) -> bool:
        """Return True when the model is loaded and the index has at least one vector."""
        self._load()
        return self._index is not None and self._index.ntotal > 0

    def _search(self, query_emb: np.ndarray, top_k: int) -> list[tuple[str, float]]:
        """Run exact inner-product search and return (image_id, cosine_score) pairs.

        Vectors stored in the index are L2-normalised, so inner product equals
        cosine similarity directly.
        """
        if not self.is_ready():
            return []
        with self._index_lock:
            k = min(top_k, self._index.ntotal)
            scores, indices = self._index.search(query_emb.astype(np.float32), k)
            return [
                (self._image_ids[idx], float(score))
                for score, idx in zip(scores[0], indices[0])
                if idx >= 0
            ]

    def feedback_centroids(
        self, query_emb: np.ndarray, positives: int, negatives: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the mean vectors of the most and the least similar images.

        Rocchio uses these as its positive and negative examples. For inner
        product, the least similar images are the nearest ones to ``-query_emb``.
        """
        query = query_emb.astype(np.float32)
        centroids = []
        with self._index_lock:
            for direction, count in ((query, positives), (-query, negatives)):
                _, indices = self._index.search(direction, min(count, self._index.ntotal))
                vectors = [self._index.reconstruct(int(i)) for i in indices[0]]
                centroids.append(np.mean(vectors, axis=0, keepdims=True))
        return centroids[0], centroids[1]

    def add_image(self, embedding: np.ndarray, image_id: str):
        """Insert an encoded image into the live FAISS index.

        The updated index is persisted to disk immediately so uploads survive
        a container restart.
        """
        self._load()
        with self._index_lock:
            if self._index is None:
                self._index = self._new_index(embedding.shape[1])
            self._index.add(embedding)
            self._image_ids.append(image_id)
            self._write_index()

    def encode_text(self, query: str) -> np.ndarray:
        """Encode a single text string into a normalised CLIP embedding."""
        return self._encode([query])

    def encode_texts(self, queries: list[str]) -> np.ndarray:
        """Encode a batch of text strings into normalised CLIP embeddings."""
        return self._encode(queries)

    def encode_image(self, image_bytes: bytes) -> np.ndarray:
        """Encode raw image bytes into a normalised CLIP embedding.

        Raises:
            InvalidImageError: if the bytes cannot be read as an image.
        """
        return self._encode([_open_image(image_bytes)])

    def search_by_embedding(self, emb: np.ndarray, top_k: int = 12) -> list[tuple[str, float]]:
        """Search the FAISS index with a precomputed embedding vector."""
        return self._search(emb, top_k)


clip_service = CLIPService()
