import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded

from app.api.routes import search, upload
from app.core.config import settings
from app.core.rate_limit import limiter

logger = logging.getLogger(__name__)

os.makedirs(settings.IMAGES_DIR, exist_ok=True)
os.makedirs(settings.INDEX_DIR, exist_ok=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load both models and the FAISS index once at startup so the first request
    does not pay the cold-start cost."""
    from app.services.clip_service import clip_service
    from app.services.reranker import reranker

    logger.info("Loading models and FAISS index...")
    clip_service.is_ready()
    reranker.load()
    logger.info("Models loaded.")
    yield


app = FastAPI(title=settings.APP_NAME, lifespan=lifespan)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.mount("/static", StaticFiles(directory="app/static"), name="static")
app.mount("/public", StaticFiles(directory="app/public"), name="public")
app.mount("/images", StaticFiles(directory=settings.IMAGES_DIR), name="images")

app.include_router(search.router, prefix="/api/search", tags=["search"])
app.include_router(upload.router, prefix="/api/upload", tags=["upload"])

templates = Jinja2Templates(directory="app/templates")


@app.get("/")
async def home(request: Request):
    """Serve the single-page search UI."""
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/api/health")
async def health():
    """Liveness probe used by Docker health checks and uptime monitors."""
    return {"status": "ok"}
