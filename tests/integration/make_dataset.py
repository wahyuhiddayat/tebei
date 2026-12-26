import csv
import itertools
from pathlib import Path

import numpy as np

from app.core.config import Settings
from app.services.image_index import ImageIndex
from tests.photos import png, unit_rows

PHOTOS = 31_783  # as many as Flickr30k
VECTOR_SIZE = 768  # of SigLIP 2 base
PHOTO_FILES = 5
QUERIES_FILE = "evaluation/indonesian_queries.csv"


def main() -> None:
    """Write an index of random vectors as large as the real one, for tests without Flickr30k."""
    settings = Settings()
    if Path(settings.CAPTIONS_FILE).exists():
        raise SystemExit(f"{settings.CAPTIONS_FILE} exists. This would mix it with random photos")
    images_dir = Path(settings.IMAGES_DIR)
    images_dir.mkdir(parents=True, exist_ok=True)
    image_ids = [f"{number}.png" for number in range(PHOTOS)]
    for image_id in image_ids[:PHOTO_FILES]:
        (images_dir / image_id).write_bytes(png((40, 120, 200)))
    with open(QUERIES_FILE, newline="", encoding="utf-8") as queries_file:
        texts = [row["english"] for row in csv.DictReader(queries_file)]
    with open(settings.CAPTIONS_FILE, "w", newline="", encoding="utf-8") as captions_file:
        writer = csv.writer(captions_file)
        writer.writerow(["image", "caption"])
        writer.writerows(zip(image_ids, itertools.cycle(texts)))
    vectors = np.random.default_rng(0).normal(size=(PHOTOS, VECTOR_SIZE))
    ImageIndex(settings.INDEX_DIR).add(unit_rows(vectors), image_ids)


if __name__ == "__main__":
    main()
