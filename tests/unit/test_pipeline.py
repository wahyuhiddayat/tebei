import json
from pathlib import Path

import pytest

from app.core.config import Settings
from app.services import image_encoder, search_pipeline
from app.services.caption_store import CaptionStore
from app.services.image_index import ImageIndex
from app.services.photo_store import LocalPhotoStore


def test_example_environment_file_is_valid():
    assert Settings(_env_file=".env.example").MAX_UPLOAD_SIZE > 0


def test_example_environment_file_matches_the_default_index():
    assert Settings(_env_file=".env.example").INDEX_DIR == Settings(_env_file=None).INDEX_DIR


def test_text_search_keeps_the_similarity_order(pipeline):
    expected = pipeline.store.search(pipeline.encoder.encode_texts(["sofa"]), 3)
    found = pipeline.search_text("sofa")
    assert [match.image_id for match in found] == [match.image_id for match in expected]


def test_a_repeated_query_is_embedded_once(pipeline):
    pipeline.search_text("sofa")
    pipeline.search_text(" sofa ")
    assert pipeline.encoder.texts == ["sofa"]


def test_a_repeated_query_finds_new_photos(pipeline):
    before = pipeline.search_text("sofa")
    pipeline.store.add("new.png", pipeline.encoder.encode_texts(["sofa"]), "A sofa.")
    after = pipeline.search_text("sofa")
    assert after[0].image_id == "new.png"
    assert after[1:] == before


def test_the_translated_query_is_searched(pipeline):
    english = pipeline.search_text("beach")
    pipeline.translate = {"pantai": "beach"}.get
    assert pipeline.search_text("pantai") == english


def test_generated_descriptions_change_the_query(pipeline):
    plain = pipeline.search_text("sofa")
    pipeline.describe = lambda query: ["a grey couch"]
    assert pipeline.search_text("sofa") != plain


def test_search_works_before_an_index_is_built(pipeline, tmp_path):
    pipeline.store = LocalPhotoStore(ImageIndex(tmp_path), CaptionStore(tmp_path / "none.txt"))
    assert pipeline.search_text("sofa") == []
    assert not pipeline.store.is_ready()


def test_index_of_another_model_is_refused(settings, local_store):
    metadata_file = Path(settings.INDEX_DIR) / "metadata.json"
    metadata = json.loads(metadata_file.read_text())
    metadata_file.write_text(json.dumps(metadata | {"model": "another"}))
    with pytest.raises(RuntimeError, match="build_index"):
        ImageIndex.load(settings.INDEX_DIR)


def test_texts_are_lowercased_and_padded_to_the_trained_length(monkeypatch):
    calls = []

    class RecordingTokenizer:
        """Records how it is called and then stops the encoder."""

        def __call__(self, texts, **options):
            """Record the call and stop before the model would run."""
            calls.append((texts, options))
            raise InterruptedError

        def to(self, _):
            """Return itself, because it also stands in for the model."""
            return self

        def eval(self):
            """Return itself, because it also stands in for the model."""
            return self

    for loader in ("AutoTokenizer", "AutoImageProcessor", "AutoModel"):
        stand_in = type(loader, (), {"from_pretrained": lambda *_, **__: RecordingTokenizer()})
        monkeypatch.setattr(image_encoder, loader, stand_in)
    with pytest.raises(InterruptedError):
        image_encoder.ImageEncoder().encode_texts(["A Dog"])
    texts, options = calls[0]
    assert texts == ["a dog"]
    assert (options["padding"], options["max_length"]) == ("max_length", 64)
    assert options["truncation"] is True


def test_gemini_is_used_only_with_a_key(settings, monkeypatch):
    class StandInTranslator:
        """Stands in for the translation model."""

        def __init__(self, *_):
            pass

        def to_english(self, query):
            """Return the query unchanged."""
            return query

    monkeypatch.setattr(search_pipeline, "ImageEncoder", lambda *_: None)
    monkeypatch.setattr(search_pipeline, "QueryTranslator", StandInTranslator)
    captions = CaptionStore(settings.CAPTIONS_FILE)
    assert search_pipeline.load_pipeline(settings, captions).describe is None
    settings.GEMINI_API_KEY = "key"
    assert search_pipeline.load_pipeline(settings, captions).describe is not None
