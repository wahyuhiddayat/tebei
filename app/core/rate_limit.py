from slowapi import Limiter
from slowapi.util import get_remote_address

from app.core.config import Settings

settings = Settings()

# With Redis, all app processes count the requests of a visitor together. If Redis
# stops, each process counts for itself instead of refusing every request.
limiter = Limiter(
    key_func=get_remote_address,
    storage_uri=settings.REDIS_URL or "memory://",
    in_memory_fallback_enabled=bool(settings.REDIS_URL),
    enabled=settings.RATE_LIMIT_ENABLED,
)
