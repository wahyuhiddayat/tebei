import logging

from qdrant_client import QdrantClient

from app.core.config import Settings
from app.services.caption_store import CaptionStore
from app.services.image_index import ImageIndex
from app.services.qdrant_store import QdrantPhotoStore

BATCH_SIZE = 256

logger = logging.getLogger("import_to_qdrant")


def import_photos(settings: Settings, store: QdrantPhotoStore) -> None:
    """Copy the saved index and captions to Qdrant, so that no photo is embedded again.

    Does nothing if Qdrant already has at least as many photos.

    Raises:
        FileNotFoundError: if no index was built.
    """
    index = ImageIndex.load(settings.INDEX_DIR)
    if len(index) == 0:
        raise FileNotFoundError(
            f"{settings.INDEX_DIR} has no index. Run: python -m scripts.build_index"
        )
    vectors = index.vectors()
    store.create(vectors.shape[1])
    if store.count() >= len(index):
        logger.info("Qdrant already has %d photos", store.count())
        return
    captions = CaptionStore(settings.CAPTIONS_FILE)
    for start in range(0, len(index), BATCH_SIZE):
        image_ids = index.image_ids[start : start + BATCH_SIZE]
        store.add_many(
            (image_id, vector, captions.first_caption(image_id))
            for image_id, vector in zip(image_ids, vectors[start:])
        )
    logger.info("Qdrant has %d photos", store.count())


def main() -> None:
    """Import the local index to the Qdrant server of QDRANT_URL."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = Settings()
    import_photos(settings, QdrantPhotoStore(QdrantClient(settings.QDRANT_URL, timeout=60)))


if __name__ == "__main__":
    main()
