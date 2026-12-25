import csv
from pathlib import Path

import numpy as np
import pytest
from httpx import ASGITransport, AsyncClient
from PIL import Image

from app.core.config import Settings
from app.core.pipeline_config import PipelineConfig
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


class FakeReranker:
    """Stands in for the cross-encoder. The score is the share of query words found."""

    def rerank(self, query, candidates, captions):
        """Return the candidates by the number of words shared with their captions."""
        words = set(query.lower().split())
        scored = [
            (image_id, len(words & set(" ".join(captions[image_id]).lower().split())) / max(1, len(words)))
            for image_id, _ in candidates
        ]
        return sorted(scored, key=lambda hit: hit[1], reverse=True)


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
def make_pipeline(settings):
    """Return a function that builds a pipeline with stand-in models from a config name."""
    encoder = FakeImageEncoder()
    index = ImageIndex(Path(settings.INDEX_DIR) / "clip", "clip")
    photos = [Image.open(Path(settings.IMAGES_DIR) / image_id) for image_id in CAPTIONS]
    index.add(encoder.encode_images(photos), list(CAPTIONS))

    def build(name: str) -> SearchPipeline:
        """Build the pipeline that ``name`` describes."""
        captions = CaptionStore(settings.CAPTIONS_FILE)
        config = PipelineConfig.from_name(name)
        return SearchPipeline(config, captions, encoder, index, FakeReranker())

    return build


@pytest.fixture
def pipeline(make_pipeline) -> SearchPipeline:
    """Return a pipeline with every component."""
    return make_pipeline("bm25+clip+rocchio+reranker")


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
