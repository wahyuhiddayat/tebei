import logging
from collections.abc import Callable
from functools import lru_cache

import requests
from deep_translator import GoogleTranslator

logger = logging.getLogger(__name__)

GEMINI_MODEL = "gemini-2.5-flash"
GEMINI_URL = (
    f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"
)
PROMPT_TEMPLATE = (
    'For the query "{query}", write 3 photo descriptions, one per line.\n'
    "Each line is a short sentence describing what the photo looks like.\n"
    "No numbering, no explanation, just 3 lines."
)


def translate_to_english(query: str) -> str:
    """Detect the language of a query and translate it to English.

    Returns:
        The translation, or the original query if translation fails.
    """
    try:
        return GoogleTranslator(source="auto", target="en").translate(query) or query
    except Exception as error:
        logger.warning("Translation failed, searching the original query: %s", error)
        return query


def create_gemini_describer(api_key: str) -> Callable[[str], list[str]]:
    """Return a function that writes photo descriptions for a query with Gemini.

    Descriptions are cached per query. When a request fails, the function logs a
    warning, returns no descriptions, and tries again on the next call.
    """

    @lru_cache(maxsize=256)
    def request_descriptions(query: str) -> tuple[str, ...]:
        """Ask Gemini for descriptions. Errors raise, so they are never cached."""
        response = requests.post(
            GEMINI_URL,
            json={
                "contents": [{"parts": [{"text": PROMPT_TEMPLATE.format(query=query)}]}],
                "generationConfig": {
                    "temperature": 0,
                    "maxOutputTokens": 1024,
                    "thinkingConfig": {"thinkingBudget": 0},
                },
            },
            # The key goes in a header because errors and logs often contain the URL.
            headers={"x-goog-api-key": api_key},
            timeout=10,
        )
        response.raise_for_status()
        text = response.json()["candidates"][0]["content"]["parts"][0]["text"]
        return tuple(line.strip() for line in text.splitlines() if line.strip())[:3]

    def describe(query: str) -> list[str]:
        """Return up to three descriptions, or none when Gemini is unavailable."""
        try:
            return list(request_descriptions(query))
        except Exception as error:
            logger.warning("Gemini query expansion failed, continuing without it: %s", error)
            return []

    return describe
