import re

from playwright.async_api import expect


async def search(page, query: str):
    """Search for a text, wait for the photos, and return what the server found."""
    await page.get_by_role("textbox", name="Describe a photo").fill(query)
    async with page.expect_response("**/api/search/text") as response:
        await page.get_by_role("button", name="Search", exact=True).click()
    await expect(page.locator("#results")).to_be_visible()
    return (await (await response.value).json())["results"]


def photo(page, number: int):
    """Return the result with this rank."""
    return page.get_by_role("button", name=re.compile(rf"^Photo {number}:"))


async def test_clicking_an_example_searches_for_it(page):
    await page.get_by_role("button", name="sunset swim").click()
    await expect(page.locator("#results")).to_be_visible()
    await expect(page.locator("#examples")).to_be_hidden()
    await expect(page.locator("#text-query")).to_have_value("sunset swim")


async def test_best_photos_are_on_the_pile_and_the_others_in_the_album(page):
    found = await search(page, "a dog outside")
    assert len(found) == 36
    pile = page.locator("#pile").get_by_role("button", name=re.compile("^Photo"))
    album = page.locator("#album").get_by_role("button", name=re.compile("^Photo"))
    await expect(pile).to_have_count(12)
    await expect(album).to_have_count(24)
    for number in (1, 5, 12, 13, 36):
        image = photo(page, number).locator("img")
        assert await image.get_attribute("src") == found[number - 1]["image_url"]
    await expect(page.locator("#panel-text .note")).to_contain_text("36 photos")


async def test_enter_starts_the_search(page):
    await page.locator("#text-query").fill("dog")
    await page.locator("#text-query").press("Enter")
    await expect(photo(page, 1)).to_be_visible()


async def test_autocomplete_works_with_the_keyboard(page):
    query = page.locator("#text-query")
    await query.press_sequentially("gar")
    await expect(page.locator(".autocomplete-item").first).to_have_text("garden")
    await query.press("ArrowDown")
    await query.press("Enter")
    await expect(photo(page, 1)).to_be_visible()
    await expect(query).to_have_value("garden")
    await expect(page.locator("#autocomplete-list")).to_be_hidden()


async def test_opened_photo_shows_its_caption_and_closes_with_escape(page):
    found = await search(page, "dog")
    number = next(i for i, match in enumerate(found, 1) if match["image_id"] != "markup.png")
    await photo(page, number).focus()
    await page.keyboard.press("Enter")
    viewer = page.get_by_role("dialog", name="Photo")
    await expect(viewer).to_be_visible()
    # The space before the full stop is a habit of Flickr30k that the page removes.
    await expect(viewer.locator("#viewer-caption")).to_have_text(
        found[number - 1]["caption"].replace(" .", ".")
    )
    await page.keyboard.press("Escape")
    await expect(viewer).to_be_hidden()


async def test_common_word_starts_a_new_search(page):
    await search(page, "dog")
    await page.locator(".related-word", has_text="garden").click()
    await expect(page.locator("#text-query")).to_have_value("garden")
    await expect(page.locator("#panel-text .note")).to_contain_text("36 photos")


async def test_captions_are_never_run_as_html(page, app):
    app.state.pipeline.search_text = lambda query, top_k: app.state.pipeline.store.search(
        app.state.pipeline.encoder.encode_texts([query]), 40
    )
    found = await search(page, "dog")
    number = [match["image_id"] for match in found].index("markup.png") + 1
    await photo(page, number).focus()
    await page.keyboard.press("Enter")
    await expect(page.locator("#viewer-caption")).to_contain_text("<img src=x")
    assert await page.evaluate("window.attacked") is None


async def test_too_many_searches_are_explained(page):
    for _ in range(15):
        await search(page, "dog")
    await page.get_by_role("button", name="Search", exact=True).click()
    await expect(page.locator("#panel-text .note")).to_have_text(
        "Too many requests. Try again in a minute"
    )


async def test_changing_tabs_returns_to_the_start(page):
    await search(page, "dog")
    await page.get_by_role("button", name="By photo").click()
    await expect(page.locator("#results")).to_be_hidden()
    await page.get_by_role("button", name="By text").click()
    await expect(page.locator("#examples")).to_be_visible()


async def test_layout_follows_the_screen_width(page):
    await search(page, "dog")
    await expect(page.locator(".album-column")).to_have_count(4)
    await page.set_viewport_size({"width": 375, "height": 812})
    await expect(page.locator(".album-column")).to_have_count(2)


async def test_phone_does_not_scroll_sideways(phone):
    width = "document.documentElement.scrollWidth"
    assert await phone.evaluate(width) == 375
    await search(phone, "dog")
    await expect(photo(phone, 36)).to_be_attached()
    assert await phone.evaluate(width) == 375
