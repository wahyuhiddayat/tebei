from fastapi import APIRouter, File, Form, HTTPException, Query, Request, UploadFile

from app.core.rate_limit import limiter
from app.models.schemas import MAX_TOP_K, SearchRequest, SearchResponse, SearchResult
from app.services.image_encoder import InvalidImageError, open_image
from app.services.image_index import Hits
from app.services.search_pipeline import SearchPipeline

# The search routes are plain functions so that FastAPI runs them in worker threads.
# As coroutines, one slow model call would block every other request.
router = APIRouter()


def build_response(query: str, hits: Hits, pipeline: SearchPipeline) -> SearchResponse:
    """Add the photo address and first caption to every hit."""
    results = [
        SearchResult(
            image_id=image_id,
            image_url=f"/images/{image_id}",
            score=round(score, 4),
            caption=pipeline.captions.first_caption(image_id),
        )
        for image_id, score in hits
    ]
    return SearchResponse(query=query, results=results, total=len(results))


@router.post("/text", response_model=SearchResponse)
@limiter.limit("15/minute")
def text_search(request: Request, search_request: SearchRequest):
    """Search photos with a natural language query.

    Rate-limited to 15 requests per minute per IP.
    """
    pipeline = request.app.state.pipeline
    hits = pipeline.search_text(search_request.query, search_request.top_k)
    return build_response(search_request.query, hits, pipeline)


@router.post("/image", response_model=SearchResponse)
@limiter.limit("10/minute")
def image_search(
    request: Request,
    image: UploadFile = File(...),
    top_k: int = Form(12, ge=1, le=MAX_TOP_K),
):
    """Find photos that look like an uploaded photo.

    Rate-limited to 10 requests per minute per IP.

    Raises:
        400: if the file cannot be read as an image.
    """
    pipeline = request.app.state.pipeline
    try:
        photo = open_image(image.file.read())
    except InvalidImageError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return build_response("image similarity search", pipeline.search_image(photo, top_k), pipeline)


@router.get("/suggestions")
async def get_suggestions(request: Request):
    """Return popular search terms derived from caption frequency."""
    return {"suggestions": request.app.state.suggestions.popular}


@router.get("/autocomplete")
async def autocomplete(request: Request, q: str = Query("", min_length=1)):
    """Return caption terms that start with the given prefix."""
    return {"results": request.app.state.suggestions.autocomplete(q)}
