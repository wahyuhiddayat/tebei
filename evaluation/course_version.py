import logging
import os
import runpy
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

NAME = "course"
COMMIT = "fbe5760"
CHECKOUT = Path("../tebei-course")

logger = logging.getLogger(__name__)


def ensure_checkout() -> None:
    """Check out the unmodified course version next to this repository."""
    if not CHECKOUT.exists():
        command = ["git", "worktree", "add", "--detach", str(CHECKOUT), COMMIT]
        subprocess.run(command, check=True, capture_output=True, text=True)
        logger.info("Checked out the course version %s to %s", COMMIT, CHECKOUT)


def build_index(index_dir: Path, device: str) -> None:
    """Run the index script of the course version.

    The script hard-codes the CPU and must stay unchanged, so only the model
    loader is replaced to choose the device.
    """
    import sentence_transformers

    original_class = sentence_transformers.SentenceTransformer
    sentence_transformers.SentenceTransformer = lambda name, **_: original_class(
        name, device=device
    )
    os.environ["INDEX_DIR"] = str(index_dir)
    runpy.run_path(str(CHECKOUT / "scripts/build_index.py"), run_name="__main__")


def load_search(
    task: str, captions_file: Path, index_dir: Path, top_k: int
) -> tuple[Callable[[str | bytes], list[str]], list[str]]:
    """Load the course version without translation and query expansion.

    The course version has no switches, so its translation function is replaced.

    Returns:
        A search function that returns image ids, and the ids of all indexed photos.

    Raises:
        RuntimeError: if the current ``app`` package was already imported.
    """
    if "app" in sys.modules:
        raise RuntimeError("The current app is already loaded, so the course version cannot be")
    # The course version reads its settings on import, so these must be set first.
    os.environ |= {
        "CAPTIONS_FILE": str(captions_file),
        "INDEX_DIR": str(index_dir),
        "GEMINI_API_KEY": "",
    }
    sys.path.insert(0, str(CHECKOUT.resolve()))
    from app.services import text_retrieval
    from app.services.clip_service import clip_service
    from app.services.image_retrieval import ImageRetriever

    clip_service.is_ready()
    text_retrieval._translate_to_english = lambda query: query
    retriever = text_retrieval.TextRetriever() if task == "text" else ImageRetriever()

    def search(query: str | bytes) -> list[str]:
        """Return the ids of the best photos for a text or an encoded photo."""
        return [hit["image_id"] for hit in retriever.search(query, top_k)]

    return search, clip_service._image_ids


if __name__ == "__main__":
    build_index(Path(sys.argv[1]), sys.argv[2])
