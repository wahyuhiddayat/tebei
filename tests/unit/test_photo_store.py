import csv

import numpy as np
import pytest
from qdrant_client import QdrantClient

from app.services.image_index import ImageIndex
from app.services.qdrant_store import QdrantPhotoStore
from scripts.import_to_qdrant import import_photos
from tests.photos import unit_rows


@pytest.fixture
def qdrant_store() -> QdrantPhotoStore:
    """Return a store in an empty in-memory Qdrant."""
    return QdrantPhotoStore(QdrantClient(":memory:"))


def random_vectors(count: int) -> np.ndarray:
    """Return unit vectors of the size that the stand-in encoder makes."""
    return unit_rows(list(np.random.default_rng(0).normal(size=(count, 48))))


def test_local_store_saves_new_photos_to_its_files(local_store, settings):
    local_store.add("new.png", random_vectors(1), "A zebra, resting.")
    assert ImageIndex.load(settings.INDEX_DIR).image_ids[-1] == "new.png"
    with open(settings.CAPTIONS_FILE, newline="", encoding="utf-8") as captions_file:
        assert list(csv.reader(captions_file))[-1] == ["new.png", "A zebra, resting."]


def test_imported_photos_rank_as_in_the_local_index(local_store, qdrant_store, settings):
    import_photos(settings, qdrant_store)
    for query in random_vectors(10):
        local = local_store.search(query[None], 3)
        remote = qdrant_store.search(query[None], 3)
        assert [(m.image_id, m.caption) for m in remote] == [(m.image_id, m.caption) for m in local]
        assert [m.score for m in remote] == pytest.approx([m.score for m in local], abs=1e-5)


def test_repeated_import_keeps_uploaded_photos(local_store, qdrant_store, settings):
    import_photos(settings, qdrant_store)
    vector = random_vectors(1)
    qdrant_store.add("new.png", vector, "A zebra.")
    import_photos(settings, qdrant_store)
    assert qdrant_store.count() == 4
    assert qdrant_store.search(vector, 1)[0].caption == "A zebra."


def test_import_without_an_index_explains_what_to_do(qdrant_store, settings):
    with pytest.raises(FileNotFoundError, match="build_index"):
        import_photos(settings, qdrant_store)


def test_qdrant_store_is_not_ready_before_the_import(qdrant_store):
    assert not qdrant_store.is_ready()
