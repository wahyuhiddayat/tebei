import faiss
import pytest

from app.core.config import Settings
from app.services import query_expansion, text_retrieval
from app.services.clip_service import clip_service


def test_example_environment_file_is_valid():
    assert Settings(_env_file=".env.example").MAX_UPLOAD_SIZE > 0


def test_index_with_the_wrong_metric_is_refused(index_dir, monkeypatch):
    index_dir.mkdir(exist_ok=True)
    faiss.write_index(faiss.IndexFlatL2(48), str(index_dir / "image_index.faiss"))
    (index_dir / "image_ids.json").write_text("[]", encoding="utf-8")
    monkeypatch.setattr(clip_service, "_index", None)
    with pytest.raises(RuntimeError, match="build_index"):
        clip_service._load_index()


def test_failed_gemini_call_is_logged_without_the_key_and_retried(monkeypatch, caplog):
    calls = []

    def failing_post(url, **_):
        calls.append(url)
        raise OSError(f"cannot reach {url}")

    monkeypatch.setattr(query_expansion.settings, "GEMINI_API_KEY", "secret-key")
    monkeypatch.setattr(query_expansion.requests, "post", failing_post)
    for _ in range(2):
        query_expansion._encode_with_llm("sunset over a harbour")
    assert len(calls) == 2
    assert "expansion" in caplog.text.lower()
    assert "secret-key" not in caplog.text


def test_failed_translation_is_logged(monkeypatch, caplog):
    class BlockedTranslator:
        """Fails the way Google does when it blocks a client."""

        def __init__(self, **_):
            pass

        def translate(self, _):
            raise ConnectionError("429")

    monkeypatch.undo()
    monkeypatch.setattr(text_retrieval, "GoogleTranslator", BlockedTranslator)
    assert text_retrieval._translate_to_english("pantai") == "pantai"
    assert "translation" in caplog.text.lower()
