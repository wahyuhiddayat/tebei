import csv
from pathlib import Path

import numpy as np
import pytest
from httpx import ASGITransport, AsyncClient
from PIL import Image

from app.core.config import Settings
from app.core.rate_limit import limiter
from app.main import create_app
from app.services.caption_store import CaptionStore
from app.services.image_index import ImageIndex
from app.services.search_pipeline import SearchPipeline
from app.services.suggestions import SearchSuggestions

CAPTIONS = {
    "dog.png": ["A dog runs on the beach.", "An animal plays outside."],
    "cat.png": ["An animal sleeps indoors.", "A cat rests on a sofa."],
    "car.png": ["A red car on a road.", "A vehicle drives past."],
}
COLORS = {"dog.png": (200, 40, 40), "cat.png": (40, 200, 40), "car.png": (40, 40, 200)}


def unit_rows(vectors: list[np.ndarray]) -> np.ndarray:
    """Return the vectors as float32 rows of length one."""
    rows = np.array(vectors, dtype=np.float32)
    return rows / np.linalg.norm(rows, axis=1, keepdims=True)


class FakeImageEncoder:
    """Stands in for an image model. Photos become their pixels, and texts a hash."""

    def encode_images(self, images):
        """Return one unit vector per photo."""
        return unit_rows([np.asarray(p.resize((4, 4)), dtype=float).ravel() - 100 for p in images])

    def encode_texts(self, texts):
        """Return one unit vector per text."""
        return unit_rows([np.random.default_rng(sum(map(ord, t))).normal(size=48) for t in texts])


@pytest.fixture
def settings(tmp_path) -> Settings:
    """Write a three-photo dataset and return settings that point at it."""
    images_dir = tmp_path / "Images"
    images_dir.mkdir()
    for image_id, color in COLORS.items():
        Image.new("RGB", (16, 16), color).save(images_dir / image_id)
    with open(tmp_path / "captions.txt", "w", newline="", encoding="utf-8") as captions_file:
        writer = csv.writer(captions_file)
        writer.writerow(["image", "caption"])
        for image_id, texts in CAPTIONS.items():
            writer.writerows([image_id, text] for text in texts)
    return Settings(
        _env_file=None,
        IMAGES_DIR=str(images_dir),
        CAPTIONS_FILE=str(tmp_path / "captions.txt"),
        INDEX_DIR=str(tmp_path / "index"),
        GEMINI_API_KEY="",
    )


@pytest.fixture
def pipeline(settings) -> SearchPipeline:
    """Return a pipeline with a stand-in image model and no translation."""
    encoder = FakeImageEncoder()
    index = ImageIndex(settings.INDEX_DIR)
    photos = [Image.open(Path(settings.IMAGES_DIR) / image_id) for image_id in CAPTIONS]
    index.add(encoder.encode_images(photos), list(CAPTIONS))
    captions = CaptionStore(settings.CAPTIONS_FILE)
    return SearchPipeline(captions, encoder, index, translate=lambda query: query)


@pytest.fixture
async def client(settings, pipeline):
    """Return an HTTP client that calls the app in-process and keeps server errors as 500."""
    app = create_app(settings)
    app.state.pipeline = pipeline
    app.state.suggestions = SearchSuggestions(
        text for texts in pipeline.captions.captions.values() for text in texts
    )
    limiter.reset()
    transport = ASGITransport(app=app, raise_app_exceptions=False)
    async with AsyncClient(transport=transport, base_url="http://test") as http_client:
        yield http_client
