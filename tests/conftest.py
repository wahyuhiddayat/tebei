import csv
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pytest
from httpx import ASGITransport, AsyncClient
from PIL import Image

EMBEDDING_SIZE = 48
CAPTIONS = {
    "dog.png": ["A dog runs on the beach.", "An animal plays outside."],
    "cat.png": ["An animal sleeps indoors.", "A cat rests on a sofa."],
    "car.png": ["A red car on a road.", "A vehicle drives past."],
}
COLORS = {"dog.png": (200, 40, 40), "cat.png": (40, 200, 40), "car.png": (40, 40, 200)}


class FakeEncoder:
    """Stands in for CLIP. Photos become normalised pixels, and texts a hash."""

    def encode(self, inputs, **_):
        """Return one unit vector per photo or text."""
        vectors = []
        for item in inputs:
            if isinstance(item, str):
                vector = np.random.default_rng(sum(map(ord, item))).normal(size=EMBEDDING_SIZE)
            else:
                vector = np.asarray(item.resize((4, 4)), dtype=float).ravel() - 100
            vectors.append(vector / np.linalg.norm(vector))
        return np.array(vectors, dtype=np.float32)


class FakeCrossEncoder:
    """Stands in for the reranker. The score grows with the number of shared words."""

    def predict(self, pairs):
        """Return one logit per (query, passage) pair."""
        shared = [len(set(q.lower().split()) & set(p.lower().split())) for q, p in pairs]
        return np.array(shared) * 4.0 - 2.0


def _create_dataset(root: Path) -> None:
    """Write a three-photo dataset and point the app settings at it."""
    (root / "Images").mkdir()
    for image_id, color in COLORS.items():
        Image.new("RGB", (16, 16), color).save(root / "Images" / image_id)
    with open(root / "captions.txt", "w", newline="", encoding="utf-8") as captions_file:
        writer = csv.writer(captions_file)
        writer.writerow(["image", "caption"])
        for image_id, texts in CAPTIONS.items():
            writer.writerows([image_id, text] for text in texts)
    os.environ |= {
        "IMAGES_DIR": str(root / "Images"),
        "CAPTIONS_FILE": str(root / "captions.txt"),
        "INDEX_DIR": str(root / "index"),
        "GEMINI_API_KEY": "",
    }


_dataset = tempfile.TemporaryDirectory()
_create_dataset(Path(_dataset.name))

# The app reads its settings on import, so the dataset has to exist first.
import faiss  # noqa: E402

from app.api.routes import search, upload  # noqa: E402
from app.core.config import settings  # noqa: E402
from app.main import app  # noqa: E402
from app.services import text_retrieval  # noqa: E402
from app.services.clip_service import clip_service  # noqa: E402
from app.services.data_store import data_store  # noqa: E402
from app.services.reranker import reranker  # noqa: E402


@pytest.fixture(autouse=True)
def fake_system(monkeypatch):
    """Reset the dataset, index, models, and rate limits, and block translation."""
    captions_before = Path(settings.CAPTIONS_FILE).read_text(encoding="utf-8")
    encoder = FakeEncoder()
    photos = [Image.open(Path(settings.IMAGES_DIR) / image_id) for image_id in CAPTIONS]
    index = faiss.IndexFlatIP(EMBEDDING_SIZE)
    index.add(encoder.encode(photos))
    monkeypatch.setattr(clip_service, "_model", encoder)
    monkeypatch.setattr(clip_service, "_index", index)
    monkeypatch.setattr(clip_service, "_image_ids", list(CAPTIONS))
    monkeypatch.setattr(reranker, "_model", FakeCrossEncoder())
    monkeypatch.setattr(text_retrieval, "_translate_to_english", lambda query: query)
    for route in (search, upload):
        if hasattr(route, "limiter"):
            route.limiter.reset()
    yield
    for photo in Path(settings.IMAGES_DIR).iterdir():
        if photo.name not in CAPTIONS:
            photo.unlink()
    Path(settings.CAPTIONS_FILE).write_text(captions_before, encoding="utf-8")
    data_store.load()


@pytest.fixture
def index_dir() -> Path:
    """Return the directory where the app saves its index."""
    return Path(settings.INDEX_DIR)


@pytest.fixture
def saved_image_ids(index_dir):
    """Return a function that reads the image ids saved next to the index."""
    return lambda: json.loads((index_dir / "image_ids.json").read_text(encoding="utf-8"))


@pytest.fixture
async def client():
    """Return an HTTP client that calls the app in-process and keeps server errors as 500."""
    transport = ASGITransport(app=app, raise_app_exceptions=False)
    async with AsyncClient(transport=transport, base_url="http://test") as http_client:
        yield http_client
