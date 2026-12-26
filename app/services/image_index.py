import json
import os
import threading
from pathlib import Path

import faiss
import numpy as np

from app.services.image_encoder import IMAGE_MODEL, IMAGE_MODEL_REVISION

Hits = list[tuple[str, float]]


class ImageIndex:
    """Exact nearest-neighbour index over the photo embeddings.

    The vectors are L2-normalised, so the inner product is the cosine similarity.
    The metadata names the model and its revision, because embeddings of
    different models must never be compared.
    """

    def __init__(self, directory: str | Path):
        self.image_ids: list[str] = []
        self._vectors: faiss.IndexFlatIP | None = None
        self._vectors_path = Path(directory) / "image_index.faiss"
        self._metadata_path = Path(directory) / "metadata.json"
        # FAISS cannot search while vectors are being added.
        self._lock = threading.RLock()

    @classmethod
    def load(cls, directory: str | Path) -> "ImageIndex":
        """Load a saved index, or return an empty one if none was built.

        Raises:
            RuntimeError: if the saved index is incomplete or belongs to another model.
        """
        index = cls(directory)
        if not index.exists():
            return index
        metadata = json.loads(index._metadata_path.read_text(encoding="utf-8"))
        vectors = faiss.read_index(str(index._vectors_path))
        usable = (
            metadata["model"] == IMAGE_MODEL
            and metadata["revision"] == IMAGE_MODEL_REVISION
            and vectors.metric_type == faiss.METRIC_INNER_PRODUCT
            and vectors.ntotal == len(metadata["image_ids"])
        )
        if not usable:
            raise RuntimeError(
                f"{index._vectors_path} does not fit {IMAGE_MODEL}. "
                "Move it away and run: python -m scripts.build_index"
            )
        index._vectors = vectors
        index.image_ids = metadata["image_ids"]
        return index

    def vectors(self) -> np.ndarray:
        """Return the embeddings of all photos, in the order of ``image_ids``."""
        return self._vectors.reconstruct_n(0, len(self))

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
        metadata = {
            "model": IMAGE_MODEL,
            "revision": IMAGE_MODEL_REVISION,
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
