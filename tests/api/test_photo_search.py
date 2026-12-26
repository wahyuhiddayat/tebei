from pathlib import Path


async def test_image_search_no_file(client):
    response = await client.post("/api/search/image")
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


async def test_photo_searches_are_rate_limited(client):
    statuses = [
        (await client.post("/api/search/image", files={"image": ("bad.png", b"nope")})).status_code
        for _ in range(11)
    ]
    assert statuses == [400] * 10 + [429]
