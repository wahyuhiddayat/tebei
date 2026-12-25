from fastapi import APIRouter, File, Form, HTTPException, Query, Request, UploadFile

from app.core.rate_limit import limiter
from app.models.schemas import MAX_TOP_K, SearchRequest, SearchResponse, SearchResult
from app.services.clip_service import InvalidImageError
from app.services.data_store import data_store
from app.services.image_retrieval import ImageRetriever
from app.services.text_retrieval import TextRetriever

# The search routes are plain functions so that FastAPI runs them in worker threads.
# As coroutines, one slow model call would block every other request.
router = APIRouter()
text_retriever = TextRetriever()
image_retriever = ImageRetriever()


@router.post("/text", response_model=SearchResponse)
@limiter.limit("15/minute")
def text_search(request: Request, search_request: SearchRequest):
    """Search images using a natural language query.

    Runs the full text pipeline: translation → LLM expansion → Rocchio PRF →
    hybrid CLIP + BM25 retrieval → RRF fusion → cross-encoder reranking.
    Rate-limited to 15 requests per minute per IP.
    """
    hits = text_retriever.search(search_request.query, top_k=search_request.top_k)
    results = [
        SearchResult(
            image_id=h["image_id"],
            image_url=f"/images/{h['image_id']}",
            score=h["score"],
            caption=h["caption"],
        )
        for h in hits
    ]
    return SearchResponse(query=search_request.query, results=results, total=len(results))


@router.post("/image", response_model=SearchResponse)
@limiter.limit("10/minute")
def image_search(
    request: Request,
    image: UploadFile = File(...),
    top_k: int = Form(12, ge=1, le=MAX_TOP_K),
):
    """Find images visually similar to an uploaded query image.

    Encodes the image with CLIP, refines the embedding with Rocchio PRF, and
    searches the FAISS index. Rate-limited to 10 requests per minute per IP.

    Raises:
        400: if the file cannot be read as an image.
    """
    try:
        hits = image_retriever.search(image.file.read(), top_k=top_k)
    except InvalidImageError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    results = [
        SearchResult(
            image_id=h["image_id"],
            image_url=f"/images/{h['image_id']}",
            score=h["score"],
            caption=h["caption"],
        )
        for h in hits
    ]
    return SearchResponse(query="image similarity search", results=results, total=len(results))


@router.get("/suggestions")
async def get_suggestions():
    """Return a curated list of popular search terms derived from caption frequency."""
    return {"suggestions": data_store.suggestions}


@router.get("/autocomplete")
async def autocomplete(q: str = Query("", min_length=1)):
    """Return autocomplete completions for the given prefix using the Patricia trie."""
    return {"results": data_store.autocomplete(q)}
