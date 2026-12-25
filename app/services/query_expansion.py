import logging
from functools import lru_cache

import numpy as np
import requests

from app.core.config import settings
from app.services.clip_service import clip_service

logger = logging.getLogger(__name__)

# Rocchio feedback weights
ALPHA = 1.0       # weight for the original query vector
BETA = 0.75       # weight for the positive-example centroid
GAMMA = 0.15      # weight for the negative-example centroid
K_FEEDBACK = 10   # number of top results used as positive pseudo-relevant examples
K_NEGATIVE = 10   # number of bottom results used as negative examples

GEMINI_MODEL = "gemini-2.5-flash"
GEMINI_URL = (
    f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}"
    ":generateContent"
)
PROMPT_TEMPLATE = (
    'For the query "{query}", write 3 photo descriptions, one per line.\n'
    "Each line is a short sentence describing what the photo looks like.\n"
    "No numbering, no explanation, just 3 lines."
)


def _rocchio_refine(query_emb: np.ndarray) -> np.ndarray:
    """Move a query embedding towards its best matches and away from its worst.

    Formula:
        refined = ALPHA * q + BETA * mean(positive) - GAMMA * mean(negative)

    The result is L2-normalised so it remains compatible with the
    inner-product similarity used by ``IndexFlatIP``.
    """
    positive, negative = clip_service.feedback_centroids(query_emb, K_FEEDBACK, K_NEGATIVE)
    refined = ALPHA * query_emb + BETA * positive - GAMMA * negative
    norm = np.linalg.norm(refined)
    if norm > 0:
        refined = refined / norm
    return refined.astype(np.float32)


@lru_cache(maxsize=256)
def _call_gemini(query: str) -> tuple[str, ...]:
    """Call the Gemini API to generate visual photo descriptions for a query.

    Results are cached by query string to avoid redundant API calls for
    repeated or popular searches. Failures raise, so they are never cached.

    Raises:
        requests.RequestException: if the request fails.
        KeyError, IndexError: if the response has no text.
    """
    payload = {
        "contents": [{"parts": [{"text": PROMPT_TEMPLATE.format(query=query)}]}],
        "generationConfig": {
            "temperature": 0,
            "maxOutputTokens": 1024,
            "thinkingConfig": {"thinkingBudget": 0},
        },
    }
    # The key goes in a header because errors and logs often contain the URL.
    resp = requests.post(
        GEMINI_URL,
        json=payload,
        headers={"x-goog-api-key": settings.GEMINI_API_KEY},
        timeout=10,
    )
    resp.raise_for_status()
    text = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
    lines = [line.strip() for line in text.strip().split("\n") if line.strip()]
    return tuple(lines[:3])


def _describe_query(query: str) -> list[str]:
    """Return LLM descriptions for a query, or none when Gemini is unavailable."""
    if not settings.GEMINI_API_KEY:
        return []
    try:
        return list(_call_gemini(query))
    except Exception as error:
        logger.warning("Gemini query expansion failed, continuing without it: %s", error)
        return []


def _encode_with_llm(query: str) -> tuple[np.ndarray, list[str]]:
    """Encode a query enriched with LLM-generated visual descriptions.

    Calls Gemini to produce up to 3 photo descriptions, then encodes the
    original query together with those descriptions using CLIP and returns
    their L2-normalised average as a single query vector. Falls back to
    encoding the raw query alone when Gemini is unavailable.
    """
    descriptions = _describe_query(query)
    if not descriptions:
        return clip_service.encode_text(query), descriptions

    all_texts = [query] + descriptions
    embeddings = clip_service.encode_texts(all_texts)
    avg_emb = np.mean(embeddings, axis=0, keepdims=True)
    avg_emb = avg_emb / np.linalg.norm(avg_emb)
    return avg_emb.astype(np.float32), descriptions


def expand_image_query(image_bytes: bytes, top_k: int = 12) -> list[tuple[str, float]]:
    """Run image-to-image search with Rocchio pseudo-relevance feedback.

    Encodes the query image with CLIP, refines the embedding using Rocchio
    PRF, then returns the top-k most similar images from the FAISS index.
    """
    emb = clip_service.encode_image(image_bytes)
    if not clip_service.is_ready():
        return []

    return clip_service.search_by_embedding(_rocchio_refine(emb), top_k)


def expand_with_llm(query: str, top_k: int = 12) -> tuple[list[tuple[str, float]], list[str]]:
    """Run text-to-image search with LLM expansion and Rocchio PRF.

    Pipeline:
    1. Call Gemini to generate visual descriptions for the query.
    2. Encode query + descriptions with CLIP and average the vectors.
    3. Refine the averaged vector with Rocchio PRF (positive + negative feedback).
    4. Search the FAISS index with the refined vector.

    Returns a tuple of (ranked results, llm descriptions used).
    """
    avg_emb, descriptions = _encode_with_llm(query)
    if not clip_service.is_ready():
        return [], descriptions

    return clip_service.search_by_embedding(_rocchio_refine(avg_emb), top_k), descriptions
