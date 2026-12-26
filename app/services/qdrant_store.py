import logging
from collections.abc import Iterable
from uuid import NAMESPACE_URL, uuid5

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, SearchParams, VectorParams

from app.services.image_encoder import IMAGE_MODEL_REVISION
from app.services.photo_store import PhotoMatch

# The name holds the model revision, because embeddings of different models must
# never be compared.
COLLECTION = f"photos-{IMAGE_MODEL_REVISION[:12]}"

logger = logging.getLogger(__name__)


class QdrantPhotoStore:
    """Keeps the photos in a Qdrant server, which many app processes can share.

    Args:
        client: the connection to the server.
        exact: compare a query with every photo. Without it Qdrant uses its
            approximate index, which is faster for millions of photos but can miss some.
    """

    def __init__(self, client: QdrantClient, exact: bool = True):
        self._client = client
        self._search_params = SearchParams(exact=exact)

    def create(self, vector_size: int) -> None:
        """Create the collection unless it exists."""
        if not self._client.collection_exists(COLLECTION):
            # The vectors have length one, so the dot product is the cosine similarity.
            self._client.create_collection(
                COLLECTION, vectors_config=VectorParams(size=vector_size, distance=Distance.DOT)
            )

    def search(self, embedding: np.ndarray, limit: int) -> list[PhotoMatch]:
        """Return the closest photos, best first."""
        found = self._client.query_points(
            COLLECTION, query=embedding[0].tolist(), limit=limit, search_params=self._search_params
        )
        return [
            PhotoMatch(point.payload["image_id"], point.score, point.payload["caption"])
            for point in found.points
        ]

    def add(self, image_id: str, embedding: np.ndarray, caption: str) -> None:
        """Save a photo and wait until every app process can find it."""
        self.add_many([(image_id, embedding[0], caption)])

    def add_many(self, photos: Iterable[tuple[str, np.ndarray, str]]) -> None:
        """Save photos. Saving a photo again replaces it, so an import can be repeated."""
        points = [
            PointStruct(
                id=str(uuid5(NAMESPACE_URL, image_id)),
                vector=vector.tolist(),
                payload={"image_id": image_id, "caption": caption},
            )
            for image_id, vector, caption in photos
        ]
        self._client.upsert(COLLECTION, points, wait=True)

    def count(self) -> int:
        """Return the number of saved photos."""
        return self._client.count(COLLECTION).count

    def is_ready(self) -> bool:
        """Return whether the server answers and has photos."""
        try:
            return self.count() > 0
        except Exception as error:
            logger.warning("Qdrant is not ready: %s", error)
            return False
