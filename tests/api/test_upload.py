from pathlib import Path

import pytest

from tests.photos import png


async def upload(client, content: bytes, caption: str = "A zebra.", name: str = "photo.png"):
    """Upload a photo and return the response."""
    return await client.post(
        "/api/upload/image", files={"image": (name, content)}, data={"caption": caption}
    )


async def test_uploaded_photo_is_found_with_its_caption(client):
    photo = png((250, 250, 10))
    uploaded = (await upload(client, photo)).json()
    response = await client.post("/api/search/image", files={"image": ("same.png", photo)})
    best = response.json()["results"][0]
    assert (best["image_id"], best["caption"]) == (uploaded["image_id"], "A zebra.")
    assert (await client.get(uploaded["image_url"])).content == photo


@pytest.mark.parametrize(
    ("content", "caption", "name", "status"),
    [
        (b"this is not a photo", "A zebra.", "photo.png", 400),
        (png((1, 2, 3)), "  ", "photo.png", 400),
        (png((1, 2, 3)), "A zebra.", "photo.gif", 400),
        (b"0" * (5 * 1024 * 1024 + 1), "A zebra.", "photo.png", 413),
    ],
    ids=["broken photo", "blank caption", "unsupported type", "too large"],
)
async def test_rejected_upload_leaves_no_file(client, settings, content, caption, name, status):
    files_before = set(Path(settings.IMAGES_DIR).iterdir())
    assert (await upload(client, content, caption, name)).status_code == status
    assert set(Path(settings.IMAGES_DIR).iterdir()) == files_before


async def test_photo_that_cannot_be_saved_leaves_no_file(client, pipeline, settings, monkeypatch):
    def failing_add(*_):
        """Stand in for a store that is down."""
        raise ConnectionError("the store is gone")

    monkeypatch.setattr(pipeline.store, "add", failing_add)
    files_before = set(Path(settings.IMAGES_DIR).iterdir())
    assert (await upload(client, png((1, 2, 3)))).status_code == 500
    assert set(Path(settings.IMAGES_DIR).iterdir()) == files_before


async def test_uploads_are_rate_limited(client):
    statuses = [(await upload(client, b"broken")).status_code for _ in range(31)]
    assert statuses == [400] * 30 + [429]
