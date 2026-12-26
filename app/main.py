import itertools
import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded

from app.api.routes import search, upload
from app.core.config import Settings
from app.core.rate_limit import limiter
from app.services.caption_store import CaptionStore
from app.services.search_pipeline import load_pipeline
from app.services.suggestions import SearchSuggestions

templates = Jinja2Templates(directory="app/templates")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the models and indexes at startup, so the first request is not slow."""
    captions = CaptionStore(app.state.settings.CAPTIONS_FILE)
    app.state.pipeline = load_pipeline(app.state.settings, captions)
    app.state.suggestions = SearchSuggestions(
        itertools.chain.from_iterable(captions.captions.values())
    )
    yield


def create_app(settings: Settings) -> FastAPI:
    """Create the web app. Models load when the server starts, not here."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    os.makedirs(settings.IMAGES_DIR, exist_ok=True)

    app = FastAPI(title=settings.APP_NAME, lifespan=lifespan)
    app.state.settings = settings
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

    app.mount("/static", StaticFiles(directory="app/static"), name="static")
    app.mount("/public", StaticFiles(directory="app/public"), name="public")
    app.mount("/images", StaticFiles(directory=settings.IMAGES_DIR), name="images")

    app.include_router(search.router, prefix="/api/search", tags=["search"])
    app.include_router(upload.router, prefix="/api/upload", tags=["upload"])
    app.add_api_route("/", home, methods=["GET"])
    app.add_api_route("/api/health", health, methods=["GET"])
    app.add_api_route("/api/ready", ready, methods=["GET"])
    return app


async def home(request: Request):
    """Serve the single-page search UI."""
    return templates.TemplateResponse(request, "index.html")


async def health():
    """Liveness probe: the process answers."""
    return {"status": "ok"}


def ready(request: Request):
    """Readiness probe: searches can be answered.

    Raises:
        503: if the photo store is empty or cannot be reached.
    """
    if not request.app.state.pipeline.store.is_ready():
        raise HTTPException(status_code=503, detail="The photo store is not ready")
    return {"status": "ready"}


app = create_app(Settings())
