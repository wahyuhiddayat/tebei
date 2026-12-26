from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from app.services.image_encoder import InvalidImageError
from app.services.image_index import ImageIndex
from scripts import build_index


class PixelEncoder:
    """Stands in for an image model whose embedding is the normalised photo."""

    def __init__(self, *_):
        self.processor = lambda images, return_tensors: {
            "pixel_values": torch.tensor(np.array([np.asarray(photo) for photo in images])).float()
        }

    def encode_pixels(self, pixels):
        """Return one unit vector per photo."""
        return torch.nn.functional.normalize(pixels.flatten(1) - 100, dim=-1).numpy()


@pytest.fixture(autouse=True)
def stand_in_model(monkeypatch):
    """Avoid loading a real model."""
    monkeypatch.setattr(build_index, "ImageEncoder", PixelEncoder)


def test_built_index_scores_an_identical_photo_as_one(settings):
    build_index.build_index(settings)
    index = ImageIndex.load(settings.INDEX_DIR)
    photo = np.asarray(Image.open(Path(settings.IMAGES_DIR) / "cat.png"))
    hits = index.search(PixelEncoder().encode_pixels(torch.tensor(photo[None]).float()), 3)
    assert hits[0][0] == "cat.png"
    assert hits[0][1] == pytest.approx(1)
    assert hits[1][1] < 0.9


def test_unreadable_photo_stops_the_build(settings):
    (Path(settings.IMAGES_DIR) / "broken.jpg").write_bytes(b"not a photo")
    with pytest.raises(InvalidImageError):
        build_index.build_index(settings)
    assert len(ImageIndex.load(settings.INDEX_DIR)) == 0


def test_existing_index_is_not_replaced(settings):
    build_index.build_index(settings)
    with pytest.raises(FileExistsError):
        build_index.build_index(settings)


def test_missing_photos_are_explained(settings):
    for path in Path(settings.IMAGES_DIR).iterdir():
        path.unlink()
    with pytest.raises(FileNotFoundError, match="has no photos"):
        build_index.build_index(settings)
