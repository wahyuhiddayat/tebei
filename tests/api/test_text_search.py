import asyncio
import time

import pytest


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


async def test_text_search_finds_the_words_of_a_repeated_query_again(client):
    first = await client.post("/api/search/text", json={"query": "sofa"})
    second = await client.post("/api/search/text", json={"query": "sofa"})
    assert first.json() == second.json()


async def test_a_query_that_is_too_long_is_rejected(client):
    response = await client.post("/api/search/text", json={"query": "a" * 501})
    assert response.status_code == 422


async def test_text_searches_are_rate_limited(client):
    statuses = [
        (await client.post("/api/search/text", json={"query": "dog"})).status_code
        for _ in range(16)
    ]
    assert statuses == [200] * 15 + [429]


async def test_text_search_empty_query(client):
    response = await client.post("/api/search/text", json={"query": "", "top_k": 5})
    assert response.status_code == 200


@pytest.mark.parametrize("top_k", [-1, 0, 1000])
async def test_search_rejects_invalid_top_k(client, top_k):
    response = await client.post("/api/search/text", json={"query": "dog", "top_k": top_k})
    assert response.status_code == 422


async def test_slow_search_does_not_block_other_requests(client, pipeline, monkeypatch):
    def slow_search(*_, **__):
        """Stand in for a search that takes a second."""
        time.sleep(1)
        return []

    monkeypatch.setattr(pipeline, "search_text", slow_search)
    slow = asyncio.create_task(client.post("/api/search/text", json={"query": "dog"}))
    started = time.perf_counter()
    await asyncio.sleep(0.05)
    await client.get("/api/health")
    assert time.perf_counter() - started < 0.5
    assert (await slow).status_code == 200
