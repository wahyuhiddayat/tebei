import csv
from pathlib import Path

from app.services.image_index import ImageIndex
from tests.test_search import png


async def upload(client, content: bytes, caption: str = "A zebra."):
    """Upload a photo and return the response."""
    return await client.post(
        "/api/upload/image", files={"image": ("photo.png", content)}, data={"caption": caption}
    )


async def test_uploaded_photo_is_searchable_and_keeps_its_caption(client, settings):
    photo = png((250, 250, 10))
    image_id = (await upload(client, photo)).json()["image_id"]

    response = await client.post("/api/search/image", files={"image": ("same.png", photo)})
    best = response.json()["results"][0]
    assert (best["image_id"], best["caption"]) == (image_id, "A zebra.")
    assert ImageIndex.load(settings.INDEX_DIR).image_ids[-1] == image_id
    with open(settings.CAPTIONS_FILE, newline="", encoding="utf-8") as captions_file:
        assert list(csv.reader(captions_file))[-1] == [image_id, "A zebra."]


async def test_broken_photo_is_rejected_without_leaving_files(client, settings):
    files_before = set(Path(settings.IMAGES_DIR).iterdir())
    response = await upload(client, b"this is not a photo")
    assert response.status_code == 400
    assert set(Path(settings.IMAGES_DIR).iterdir()) == files_before


async def test_blank_caption_is_rejected(client):
    assert (await upload(client, png((1, 2, 3)), caption="  ")).status_code == 400


async def test_uploads_are_rate_limited(client):
    statuses = [(await upload(client, b"broken")).status_code for _ in range(31)]
    assert statuses[-1] == 429
    assert 429 not in statuses[:30]
