import csv
import threading
from pathlib import Path


class CaptionStore:
    """The captions of every photo, kept in a CSV file.

    The file has a header and one ``image_name,caption`` row per caption. Rows
    without a photo name are ignored.
    """

    def __init__(self, path: str | Path):
        self._path = Path(path)
        self.captions: dict[str, list[str]] = {}
        self._write_lock = threading.Lock()
        if self._path.exists():
            self._read()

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

    def first_caption(self, image_id: str) -> str:
        """Return the caption shown with a photo, or an empty string."""
        return next(iter(self.captions.get(image_id, [])), "")

    def add(self, image_id: str, caption: str) -> None:
        """Save the caption of a new photo."""
        with self._write_lock:
            self._append_to_file(image_id, caption)
            self.captions[image_id] = [*self.captions.get(image_id, []), caption]

    def _append_to_file(self, image_id: str, caption: str) -> None:
        """Add one row to the caption file, starting on a new line."""
        content = self._path.read_bytes() if self._path.exists() else b""
        with open(self._path, "a", newline="", encoding="utf-8") as captions_file:
            if not content:
                captions_file.write("image,caption\n")
            elif not content.endswith(b"\n"):
                captions_file.write("\n")
            csv.writer(captions_file).writerow([image_id, caption])
