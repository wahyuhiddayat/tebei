import pytest
import torch

from app.services import translation
from app.services.translation import EnglishDetector, QueryTranslator

CAPTIONS = ["A dog runs on the beach."] * 5 + ["A red bus.", "Anjing lari di pantai."]


@pytest.mark.parametrize(
    ("query", "english"),
    [
        ("dog on the BEACH!", True),
        ("the dog runs fast", True),
        ("anjing di pantai", False),
        ("dog di pantai", False),
        ("", True),
        ("123", True),
    ],
)
def test_language_is_recognised_by_common_caption_words(query, english):
    assert EnglishDetector(CAPTIONS).is_english(query) is english


def test_only_indonesian_queries_reach_the_model(monkeypatch):
    translated = []

    class StandInTokenizer:
        """Records the texts to translate and returns a fixed translation."""

        def __call__(self, text, **_):
            """Record the translated text."""
            translated.append(text)
            return self

        def to(self, _):
            """Return no tokens, because the model ignores them."""
            return {}

        def decode(self, *_, **__):
            """Return the translation."""
            return "a dog"

    class StandInModel:
        """Generates one empty sequence."""

        def to(self, _):
            """Return the model itself."""
            return self

        eval = lambda self: self  # noqa: E731

        def generate(self, **_):
            """Return tokens that the tokenizer ignores."""
            return torch.zeros(1, 1)

    monkeypatch.setattr(
        translation.MarianTokenizer, "from_pretrained", lambda *_, **__: StandInTokenizer()
    )
    monkeypatch.setattr(translation.MarianMTModel, "from_pretrained", lambda *_, **__: StandInModel())
    translator = QueryTranslator(EnglishDetector(CAPTIONS))
    assert translator.to_english("a dog on the beach") == "a dog on the beach"
    assert translator.to_english("anjing") == "a dog"
    assert translated == ["anjing"]
