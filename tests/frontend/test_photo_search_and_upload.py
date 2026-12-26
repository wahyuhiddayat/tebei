from pathlib import Path

import pytest
from playwright.async_api import expect

from tests.photos import png

NEW_PHOTO = {"name": "new.png", "mimeType": "image/png", "buffer": png((250, 250, 10))}


async def find_similar(page, photo) -> None:
    """Search with a photo and wait for the results."""
    await page.get_by_role("button", name="By photo").click()
    await page.locator("#search-file").set_input_files(photo)
    await page.get_by_role("button", name="Find similar photos").click()
    await expect(page.get_by_role("heading", name="Similar to your photo")).to_be_visible()


async def test_a_photo_finds_itself_first(page, settings):
    await find_similar(page, Path(settings.IMAGES_DIR) / "photo-7.png")
    best = page.locator("#pile").get_by_role("button", name="Photo 1:")
    assert await best.locator("img").get_attribute("src") == "/images/photo-7.png"


async def test_photo_search_needs_a_photo(page):
    await page.get_by_role("button", name="By photo").click()
    button = page.get_by_role("button", name="Find similar photos")
    await expect(button).to_be_disabled()
    await page.locator("#search-file").set_input_files(NEW_PHOTO)
    await expect(button).to_be_enabled()
    await page.locator("#search-clear").click()
    await expect(button).to_be_disabled()


async def test_unreadable_photo_is_explained(page):
    await page.get_by_role("button", name="By photo").click()
    await page.locator("#search-file").set_input_files({**NEW_PHOTO, "buffer": b"not a photo"})
    await page.get_by_role("button", name="Find similar photos").click()
    await expect(page.locator("#panel-image .note.error")).not_to_be_empty()


async def test_uploaded_photo_can_be_found(page):
    await page.get_by_role("button", name="Upload", exact=True).click()
    await page.locator("#upload-file").set_input_files(NEW_PHOTO)
    upload = page.get_by_role("button", name="Upload photo")
    note = page.locator("#panel-upload .note")

    await upload.click()
    await expect(note).to_have_text("Write a caption first")

    await page.get_by_label("Caption").fill("A zebra at noon")
    await upload.click()
    await expect(note).to_contain_text("Photo added")
    await expect(upload).to_be_disabled()

    await find_similar(page, NEW_PHOTO)
    await expect(page.get_by_role("button", name="Photo 1: A zebra at noon")).to_be_visible()


@pytest.mark.parametrize("tab", ["By photo", "Upload"])
async def test_decorative_film_does_not_react_to_the_mouse(page, tab):
    await page.get_by_role("button", name=tab, exact=True).click()
    for frame in await page.locator("#film-rolls .film-frame").all():
        box = await frame.bounding_box()
        await page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
        assert not await frame.evaluate("frame => frame.matches(':hover')")
