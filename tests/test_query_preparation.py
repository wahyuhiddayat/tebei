from app.services import query_preparation


def test_failed_gemini_call_is_logged_without_the_key_and_retried(monkeypatch, caplog):
    calls = []

    def failing_post(url, **_):
        calls.append(url)
        raise OSError(f"cannot reach {url}")

    monkeypatch.setattr(query_preparation.requests, "post", failing_post)
    describe = query_preparation.create_gemini_describer("secret-key")
    assert describe("sunset") == describe("sunset") == []
    assert len(calls) == 2
    assert "expansion" in caplog.text.lower()
    assert "secret-key" not in caplog.text


def test_failed_translation_is_logged(monkeypatch, caplog):
    class BlockedTranslator:
        """Fails the way Google does when it blocks a client."""

        def __init__(self, **_):
            pass

        def translate(self, _):
            """Refuse the request."""
            raise ConnectionError("429")

    monkeypatch.setattr(query_preparation, "GoogleTranslator", BlockedTranslator)
    assert query_preparation.translate_to_english("pantai") == "pantai"
    assert "translation" in caplog.text.lower()
