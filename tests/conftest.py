import csv
from pathlib import Path

import pytest
from fastapi import FastAPI
from PIL import Image

from app.core.config import Settings
from app.core.rate_limit import limiter
from app.main import create_app
from app.services.caption_store import CaptionStore
from app.services.image_index import ImageIndex
from app.services.photo_store import LocalPhotoStore, PhotoStore
from app.services.search_pipeline import SearchPipeline
from app.services.suggestions import SearchSuggestions
from tests.photos import FakeImageEncoder, color_of


@pytest.fixture
def photo_captions() -> dict[str, list[str]]:
    """Return the captions of the photos in the test dataset."""
    return {
        "dog.png": ["A dog runs on the beach.", "An animal plays outside."],
        "cat.png": ["An animal sleeps indoors.", "A cat rests on a sofa."],
        "car.png": ["A red car on a road.", "A vehicle drives past."],
    }


@pytest.fixture
def settings(tmp_path, photo_captions) -> Settings:
    """Write the test dataset and return settings that point at it."""
    images_dir = tmp_path / "Images"
    images_dir.mkdir()
    for number, image_id in enumerate(photo_captions):
        Image.new("RGB", (16, 16), color_of(number)).save(images_dir / image_id)
    with open(tmp_path / "captions.txt", "w", newline="", encoding="utf-8") as captions_file:
        writer = csv.writer(captions_file)
        writer.writerow(["image", "caption"])
        for image_id, texts in photo_captions.items():
            writer.writerows([image_id, text] for text in texts)
    return Settings(
        _env_file=None,
        IMAGES_DIR=str(images_dir),
        CAPTIONS_FILE=str(tmp_path / "captions.txt"),
        INDEX_DIR=str(tmp_path / "index"),
        GEMINI_API_KEY="",
        QDRANT_URL="",
        REDIS_URL="",
    )


@pytest.fixture
def local_store(settings, photo_captions) -> LocalPhotoStore:
    """Return a store of the test dataset in local files."""
    index = ImageIndex(settings.INDEX_DIR)
    photos = [Image.open(Path(settings.IMAGES_DIR) / image_id) for image_id in photo_captions]
    index.add(FakeImageEncoder().encode_images(photos), list(photo_captions))
    return LocalPhotoStore(index, CaptionStore(settings.CAPTIONS_FILE))


@pytest.fixture
def photo_store(local_store) -> PhotoStore:
    """Return the store that the app under test uses."""
    return local_store


@pytest.fixture
def pipeline(photo_store) -> SearchPipeline:
    """Return a pipeline with a stand-in image model and no translation."""
    return SearchPipeline(FakeImageEncoder(), photo_store, translate=lambda query: query)


@pytest.fixture
def app(settings, pipeline, photo_captions) -> FastAPI:
    """Return the app as it is after startup, without loading real models."""
    app = create_app(settings)
    app.state.pipeline = pipeline
    app.state.suggestions = SearchSuggestions(
        text for texts in photo_captions.values() for text in texts
    )
    limiter.reset()
    return app
