from app.services import query_expansion


def test_failed_gemini_call_is_logged_without_the_key_and_retried(monkeypatch, caplog):
    calls = []

    def failing_post(url, **_):
        """Stand in for a connection that fails."""
        calls.append(url)
        raise OSError(f"cannot reach {url}")

    monkeypatch.setattr(query_expansion.requests, "post", failing_post)
    describe = query_expansion.create_gemini_describer("secret-key")
    assert describe("sunset") == describe("sunset") == []
    assert len(calls) == 2
    assert "expansion" in caplog.text.lower()
    assert "secret-key" not in caplog.text
