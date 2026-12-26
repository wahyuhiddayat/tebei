from dataclasses import dataclass
from typing import Protocol

import numpy as np

from app.services.caption_store import CaptionStore
from app.services.image_index import ImageIndex


@dataclass(frozen=True)
class PhotoMatch:
    """A photo found by a search, with its cosine similarity to the query."""

    image_id: str
    score: float
    caption: str


class PhotoStore(Protocol):
    """Where the embeddings and captions of the photos are kept and searched."""

    def search(self, embedding: np.ndarray, limit: int) -> list[PhotoMatch]:
        """Return the photos closest to one unit vector of shape (1, size), best first."""

    def add(self, image_id: str, embedding: np.ndarray, caption: str) -> None:
        """Save a new photo, which every following search can find."""

    def is_ready(self) -> bool:
        """Return whether there are photos to search."""


class LocalPhotoStore:
    """Keeps the photos in memory and in local files. Only one app process may use it."""

    def __init__(self, index: ImageIndex, captions: CaptionStore):
        self._index = index
        self._captions = captions

    def search(self, embedding: np.ndarray, limit: int) -> list[PhotoMatch]:
        """Return the closest photos, best first."""
        return [
            PhotoMatch(image_id, score, self._captions.first_caption(image_id))
            for image_id, score in self._index.search(embedding, limit)
        ]

    def add(self, image_id: str, embedding: np.ndarray, caption: str) -> None:
        """Append a photo to the index and caption files."""
        self._index.add(embedding, [image_id])
        self._captions.add(image_id, caption)

    def is_ready(self) -> bool:
        """Return whether an index was built."""
        return len(self._index) > 0
