from pydantic_settings import BaseSettings, SettingsConfigDict

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".jpe", ".jfif", ".png", ".webp")


class Settings(BaseSettings):
    """Application settings loaded from environment variables or a .env file.

    All fields have sensible defaults so the application can run without a
    .env file during development.
    """

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    APP_NAME: str = "Text-Image Search Engine"
    IMAGES_DIR: str = "data/raw/Images"
    CAPTIONS_FILE: str = "data/raw/captions.txt"
    INDEX_DIR: str = "data/index/siglip2"
    MAX_UPLOAD_SIZE: int = 5 * 1024 * 1024
    GEMINI_API_KEY: str = ""
    DEVICE: str = "cpu"
    # Without these addresses the app keeps everything in one process.
    QDRANT_URL: str = ""
    REDIS_URL: str = ""
    EXACT_SEARCH: bool = True
    RATE_LIMIT_ENABLED: bool = True
