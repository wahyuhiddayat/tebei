import csv
import logging
import re
import threading
from pathlib import Path

from rank_bm25 import BM25Okapi

from app.services.image_index import Hits

logger = logging.getLogger(__name__)


def tokenize(text: str) -> list[str]:
    """Split text into lowercase words without punctuation."""
    return re.findall(r"\w+", text.lower())


class CaptionStore:
    """The captions of every photo and a BM25 index over them.

    The caption file is a CSV with a header and one ``image_name,caption`` row
    per caption. Rows without a photo name are ignored.
    """

    def __init__(self, path: str | Path):
        self._path = Path(path)
        self.captions: dict[str, list[str]] = {}
        # The index and its ids are replaced together, so a search never mixes versions.
        self._bm25: tuple[BM25Okapi, list[str]] | None = None
        self._write_lock = threading.Lock()
        if self._path.exists():
            self._read()
            self._build_bm25()

    def _read(self) -> None:
        """Read the caption file into ``captions``."""
        with open(self._path, newline="", encoding="utf-8") as captions_file:
            rows = csv.reader(captions_file)
            next(rows, None)
            for row in rows:
                image_id = row[0].strip() if row else ""
                if image_id:
                    caption = row[1].strip() if len(row) > 1 else ""
                    self.captions.setdefault(image_id, []).append(caption)

    def _build_bm25(self) -> None:
        """Index the joined captions of every photo."""
        image_ids = list(self.captions)
        documents = [tokenize(" ".join(self.captions[image_id])) for image_id in image_ids]
        if any(documents):
            self._bm25 = (BM25Okapi(documents), image_ids)
            logger.info("BM25 index built for %d photos", len(documents))

    def search(self, query: str, limit: int) -> Hits:
        """Return the photos whose captions share words with the query, best first.

        Photos with equal scores keep the order of the caption file.
        """
        if self._bm25 is None:
            return []
        bm25, image_ids = self._bm25
        scores = bm25.get_scores(tokenize(query))
        best = (-scores).argsort(kind="stable")[:limit]
        return [(image_ids[i], float(scores[i])) for i in best if scores[i] > 0]

    def first_caption(self, image_id: str) -> str:
        """Return the caption shown with a photo, or an empty string."""
        return next(iter(self.captions.get(image_id, [])), "")

    def add(self, image_id: str, caption: str) -> None:
        """Save the caption of a new photo and make it searchable.

        BM25 cannot be extended, so its index is built again.
        """
        with self._write_lock:
            self._append_to_file(image_id, caption)
            self.captions[image_id] = [*self.captions.get(image_id, []), caption]
            self._build_bm25()

    def _append_to_file(self, image_id: str, caption: str) -> None:
        """Add one row to the caption file, starting on a new line."""
        content = self._path.read_bytes() if self._path.exists() else b""
        with open(self._path, "a", newline="", encoding="utf-8") as captions_file:
            if not content:
                captions_file.write("image,caption\n")
            elif not content.endswith(b"\n"):
                captions_file.write("\n")
            csv.writer(captions_file).writerow([image_id, caption])
