import pytest
from httpx import ASGITransport, AsyncClient
from qdrant_client import QdrantClient

from app.services.photo_store import PhotoStore
from app.services.qdrant_store import QdrantPhotoStore
from scripts.import_to_qdrant import import_photos


@pytest.fixture(params=["local", "qdrant"])
def photo_store(request, settings, local_store) -> PhotoStore:
    """Return each kind of store, so that every API test runs with both."""
    if request.param == "local":
        return local_store
    store = QdrantPhotoStore(QdrantClient(":memory:"))
    import_photos(settings, store)
    return store


@pytest.fixture
async def client(app):
    """Return an HTTP client that calls the app in-process and keeps server errors as 500."""
    transport = ASGITransport(app=app, raise_app_exceptions=False)
    async with AsyncClient(transport=transport, base_url="http://test") as http_client:
        yield http_client
