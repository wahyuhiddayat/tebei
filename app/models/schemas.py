from typing import List

from pydantic import BaseModel, Field

MAX_TOP_K = 100


class SearchRequest(BaseModel):
    """Payload for a text-to-image search request."""

    query: str = Field(max_length=500)
    top_k: int = Field(default=12, ge=1, le=MAX_TOP_K)


class SearchResult(BaseModel):
    """A single ranked result returned by the search pipeline."""

    image_id: str
    image_url: str
    score: float
    caption: str


class SearchResponse(BaseModel):
    """Full response envelope for both text and image search endpoints."""

    query: str
    results: List[SearchResult]
    total: int
