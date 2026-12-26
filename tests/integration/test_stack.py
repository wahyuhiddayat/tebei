import asyncio
import os
import secrets
from collections import Counter

import pytest
from httpx import AsyncClient

from tests.photos import png

STACK_URL = os.environ.get("TEBEI_STACK_URL", "")
pytestmark = pytest.mark.skipif(not STACK_URL, reason="TEBEI_STACK_URL is not set")


@pytest.fixture
async def stack():
    """Return a client of the running stack."""
    async with AsyncClient(base_url=STACK_URL, timeout=60) as client:
        yield client


@pytest.fixture
async def unused_rate_limit():
    """Wait until the photo searches of other tests no longer count."""
    await asyncio.sleep(61)


async def test_search_works_through_the_load_balancer(stack):
    response = await stack.post("/api/search/text", json={"query": "anjing lari di pantai"})
    assert response.status_code == 200
    assert response.json()["total"] == 12


async def test_nginx_serves_the_page_and_its_files(stack):
    assert "Describe a photo" in (await stack.get("/")).text
    for path in ("/static/css/style.css", "/images/0.png"):
        response = await stack.get(path)
        assert response.status_code == 200
        assert "max-age" in response.headers["cache-control"]


async def test_uploaded_photo_is_found_by_every_replica(stack, unused_rate_limit):
    photo = png(tuple(secrets.token_bytes(3)))
    uploaded = await stack.post(
        "/api/upload/image", files={"image": ("new.png", photo)}, data={"caption": "A zebra."}
    )
    image_id = uploaded.json()["image_id"]
    replicas = set()
    for _ in range(9):
        response = await stack.post("/api/search/image", files={"image": ("new.png", photo)})
        # Earlier runs may have left a photo of the same colour, so the best few count.
        assert image_id in [match["image_id"] for match in response.json()["results"]]
        replicas.add(response.headers["x-served-by"])
    assert len(replicas) > 1
    assert (await stack.get(uploaded.json()["image_url"])).content == photo


async def test_replicas_share_one_rate_limit(stack, unused_rate_limit):
    responses = [
        await stack.post(
            "/api/search/image",
            files={"image": ("bad.png", b"not a photo")},
            headers={"X-Forwarded-For": f"10.0.0.{number}"},
        )
        for number in range(14)
    ]
    assert Counter(response.status_code for response in responses) == {400: 10, 429: 4}
    assert len({response.headers["x-served-by"] for response in responses}) > 1
