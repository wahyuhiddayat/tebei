async def test_health(client):
    response = await client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


async def test_ready_once_there_are_photos(client):
    assert (await client.get("/api/ready")).status_code == 200


async def test_not_ready_while_the_store_is_unavailable(client, pipeline, monkeypatch):
    monkeypatch.setattr(pipeline.store, "is_ready", lambda: False)
    assert (await client.get("/api/ready")).status_code == 503
    assert (await client.get("/api/health")).status_code == 200


async def test_home(client):
    response = await client.get("/")
    assert response.status_code == 200


async def test_photos_are_served(client):
    response = await client.get("/images/dog.png")
    assert response.headers["content-type"] == "image/png"


async def test_autocomplete_completes_caption_words(client):
    response = await client.get("/api/search/autocomplete", params={"q": "Bea"})
    assert response.json() == {"results": ["beach"]}


async def test_popular_searches(client):
    response = await client.get("/api/search/suggestions")
    assert "beach" in " ".join(response.json()["suggestions"])
