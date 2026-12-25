from pathlib import Path

import faiss

from app.core.config import settings
from scripts import build_index
from tests.conftest import CAPTIONS, FakeEncoder


def test_built_index_scores_an_identical_photo_as_one(index_dir, saved_image_ids, monkeypatch):
    monkeypatch.setattr(build_index, "SentenceTransformer", lambda *_, **__: FakeEncoder())
    build_index.main()

    photo = build_index.Image.open(Path(settings.IMAGES_DIR) / "cat.png")
    index = faiss.read_index(str(index_dir / "image_index.faiss"))
    scores, positions = index.search(FakeEncoder().encode([photo]), len(CAPTIONS))
    assert saved_image_ids()[positions[0][0]] == "cat.png"
    assert scores[0][0] > 0.999
    assert scores[0][0] > scores[0][1]
