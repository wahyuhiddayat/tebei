import json
import os
import threading
from pathlib import Path

import faiss
import numpy as np

from app.core.pipeline_config import IMAGE_MODELS

Hits = list[tuple[str, float]]


class ImageIndex:
    """Exact nearest-neighbour index over the photo embeddings of one model.

    The vectors are L2-normalised, so the inner product is the cosine similarity.
    Each model has its own directory. The metadata names the model and its
    revision, because embeddings of different models must never be compared.
    """

    def __init__(self, directory: Path, model_name: str):
        self.model_name = model_name
        self.image_ids: list[str] = []
        self._vectors: faiss.IndexFlatIP | None = None
        self._vectors_path = directory / "image_index.faiss"
        self._metadata_path = directory / "metadata.json"
        # FAISS cannot search while vectors are being added.
        self._lock = threading.RLock()

    @classmethod
    def load(cls, root: str | Path, model_name: str) -> "ImageIndex":
        """Load the index of a model, or return an empty one if none was built.

        Raises:
            RuntimeError: if the saved index is incomplete or belongs to another model.
        """
        index = cls(Path(root) / model_name, model_name)
        if not index.exists():
            return index
        metadata = json.loads(index._metadata_path.read_text(encoding="utf-8"))
        vectors = faiss.read_index(str(index._vectors_path))
        usable = (
            metadata["model"] == IMAGE_MODELS[model_name].repository
            and metadata["revision"] == IMAGE_MODELS[model_name].revision
            and vectors.metric_type == faiss.METRIC_INNER_PRODUCT
            and vectors.ntotal == len(metadata["image_ids"])
        )
        if not usable:
            raise RuntimeError(
                f"{index._vectors_path} does not fit {model_name}. "
                f"Run: python -m scripts.build_index --model {model_name}"
            )
        index._vectors = vectors
        index.image_ids = metadata["image_ids"]
        return index

    def exists(self) -> bool:
        """Return whether this index was saved before."""
        return self._metadata_path.exists()

    def __len__(self) -> int:
        """Return the number of indexed photos."""
        return len(self.image_ids)

    def add(self, embeddings: np.ndarray, image_ids: list[str]) -> None:
        """Append photos and save the index, so that uploads survive a restart."""
        with self._lock:
            if self._vectors is None:
                self._vectors = faiss.IndexFlatIP(embeddings.shape[1])
            self._vectors.add(embeddings)
            self.image_ids.extend(image_ids)
            self._save()

    def _save(self) -> None:
        """Write the vectors and then the metadata, replacing each file in one step."""
        spec = IMAGE_MODELS[self.model_name]
        metadata = {
            "model": spec.repository,
            "revision": spec.revision,
            "image_ids": self.image_ids,
        }
        self._vectors_path.parent.mkdir(parents=True, exist_ok=True)
        partial_vectors = self._vectors_path.with_suffix(".partial")
        partial_metadata = self._metadata_path.with_suffix(".partial")
        faiss.write_index(self._vectors, str(partial_vectors))
        partial_metadata.write_text(json.dumps(metadata, ensure_ascii=False), encoding="utf-8")
        os.replace(partial_vectors, self._vectors_path)
        os.replace(partial_metadata, self._metadata_path)

    def search(self, embedding: np.ndarray, limit: int) -> Hits:
        """Return the most similar photos with their cosine similarity."""
        with self._lock:
            if not self.image_ids:
                return []
            scores, positions = self._vectors.search(embedding, min(limit, len(self)))
            return [
                (self.image_ids[position], float(score))
                for position, score in zip(positions[0], scores[0])
            ]

    def centroid(self, embedding: np.ndarray, count: int) -> np.ndarray:
        """Return the mean vector of the ``count`` photos closest to ``embedding``."""
        with self._lock:
            _, positions = self._vectors.search(embedding, min(count, len(self)))
            vectors = [self._vectors.reconstruct(int(position)) for position in positions[0]]
        return np.mean(vectors, axis=0, keepdims=True)
