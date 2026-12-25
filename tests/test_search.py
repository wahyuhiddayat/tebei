import asyncio
import io
import time
from pathlib import Path

import pytest
from PIL import Image


async def test_health(client):
    response = await client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


async def test_home(client):
    response = await client.get("/")
    assert response.status_code == 200


async def test_autocomplete_completes_caption_words(client):
    response = await client.get("/api/search/autocomplete", params={"q": "Bea"})
    assert response.json() == {"results": ["beach"]}


async def test_text_search_returns_results(client):
    response = await client.post("/api/search/text", json={"query": "dog", "top_k": 5})
    assert response.status_code == 200
    data = response.json()
    assert data["total"] > 0
    assert len(data["results"]) > 0


async def test_text_search_result_structure(client):
    response = await client.post("/api/search/text", json={"query": "beach", "top_k": 3})
    assert response.status_code == 200
    results = response.json()["results"]
    for r in results:
        assert "image_id" in r
        assert "image_url" in r
        assert "score" in r
        assert "caption" in r


async def test_text_search_respects_top_k(client):
    response = await client.post("/api/search/text", json={"query": "sunset", "top_k": 2})
    assert response.status_code == 200
    assert len(response.json()["results"]) == 2


async def test_text_search_empty_query(client):
    response = await client.post("/api/search/text", json={"query": "", "top_k": 5})
    assert response.status_code == 200


async def test_image_search_no_file(client):
    response = await client.post("/api/search/image")
    assert response.status_code == 422


@pytest.mark.parametrize("top_k", [-1, 0, 1000])
async def test_search_rejects_invalid_top_k(client, top_k):
    response = await client.post("/api/search/text", json={"query": "dog", "top_k": top_k})
    assert response.status_code == 422


async def test_identical_photo_ranks_first_with_the_highest_score(client, settings):
    photo = (Path(settings.IMAGES_DIR) / "cat.png").read_bytes()
    response = await client.post("/api/search/image", files={"image": ("cat.png", photo)})
    results = response.json()["results"]
    scores = [result["score"] for result in results]
    assert results[0]["image_id"] == "cat.png"
    assert scores == sorted(scores, reverse=True)
    assert scores[0] > 0.9


async def test_image_search_rejects_a_file_that_is_not_a_photo(client):
    response = await client.post("/api/search/image", files={"image": ("bad.png", b"nope")})
    assert response.status_code == 400


async def test_slow_search_does_not_block_other_requests(client, pipeline, monkeypatch):
    def slow_search(*_, **__):
        time.sleep(1)
        return []

    monkeypatch.setattr(pipeline, "search_text", slow_search)
    slow = asyncio.create_task(client.post("/api/search/text", json={"query": "dog"}))
    started = time.perf_counter()
    await asyncio.sleep(0.05)
    await client.get("/api/health")
    assert time.perf_counter() - started < 0.5
    assert (await slow).status_code == 200


def png(color: tuple[int, int, int]) -> bytes:
    """Return a one-colour PNG photo."""
    photo = io.BytesIO()
    Image.new("RGB", (16, 16), color).save(photo, "PNG")
    return photo.getvalue()
