import threading
import time

import pytest
import uvicorn
from playwright.async_api import Browser, Page, async_playwright

from app.services.photo_store import LocalPhotoStore

DESKTOP = {"width": 1280, "height": 800}


@pytest.fixture
def photo_captions() -> dict[str, list[str]]:
    """Return enough photos for a full page of 36 results. One caption contains HTML."""
    captions = {f"photo-{number}.png": [f"A dog plays in garden {number} ."] for number in range(39)}
    captions["markup.png"] = ["<img src=x onerror='window.attacked = true'> dog"]
    return captions


@pytest.fixture
def photo_store(local_store) -> LocalPhotoStore:
    """Return the store of the photos above."""
    return local_store


@pytest.fixture
def site_url(app):
    """Serve the app on a free port and return its address."""
    # Uvicorn would otherwise replace the event loop of the tests as well.
    config = uvicorn.Config(app, port=0, lifespan="off", loop="none", log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run)
    thread.start()
    while not server.started:
        assert thread.is_alive(), "the server stopped while starting"
        time.sleep(0.01)
    yield "http://127.0.0.1:%d" % server.servers[0].sockets[0].getsockname()[1]
    server.should_exit = True
    thread.join()


@pytest.fixture
async def browser():
    """Return a headless Chromium."""
    async with async_playwright() as playwright:
        chromium = await playwright.chromium.launch()
        yield chromium
        await chromium.close()


async def open_page(browser: Browser, site_url: str, **options) -> Page:
    """Open the home page and block other sites, so that tests need no internet."""
    page = await browser.new_page(**options)
    page.set_default_timeout(10_000)
    await page.route(lambda url: not url.startswith((site_url, "blob:")), lambda route: route.abort())
    await page.goto(site_url)
    return page


@pytest.fixture
async def page(browser, site_url) -> Page:
    """Return the home page in a desktop window."""
    return await open_page(browser, site_url, viewport=DESKTOP)


@pytest.fixture
async def phone(browser, site_url) -> Page:
    """Return the home page on a phone."""
    return await open_page(
        browser, site_url, viewport={"width": 375, "height": 812}, has_touch=True, is_mobile=True
    )
