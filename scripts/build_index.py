import argparse
import logging
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import BaseImageProcessor

from app.core.config import IMAGE_EXTENSIONS, Settings
from app.services.image_encoder import IMAGE_MODEL, ImageEncoder, open_image, preprocess
from app.services.image_index import ImageIndex

BATCH_SIZE = 64
LOG_EVERY_BATCHES = 50

logger = logging.getLogger("build_index")


class PhotoFiles(Dataset):
    """Reads and preprocesses photos, so that worker processes can share the work."""

    def __init__(self, paths: list[Path], processor: BaseImageProcessor):
        self._paths = paths
        self._processor = processor

    def __len__(self) -> int:
        """Return the number of photos."""
        return len(self._paths)

    def __getitem__(self, position: int) -> torch.Tensor:
        """Return the pixels of one photo.

        Raises:
            InvalidImageError: if the photo cannot be read.
        """
        photo = open_image(self._paths[position].read_bytes())
        return preprocess(self._processor, [photo])[0]


def build_index(settings: Settings, workers: int = 0) -> ImageIndex:
    """Embed every photo in the image directory and save the search index.

    Args:
        settings: where the photos and the index are, and which device to use.
        workers: number of processes that read photos. 0 reads them in this process.

    Raises:
        FileExistsError: if there already is an index.
        FileNotFoundError: if there are no photos.
    """
    index = ImageIndex(settings.INDEX_DIR)
    if index.exists():
        raise FileExistsError(f"{settings.INDEX_DIR} already has an index")
    paths = sorted(
        path
        for path in Path(settings.IMAGES_DIR).iterdir()
        if path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not paths:
        raise FileNotFoundError(f"{settings.IMAGES_DIR} has no photos")
    logger.info("Encoding %d photos with %s on %s", len(paths), IMAGE_MODEL, settings.DEVICE)
    encoder = ImageEncoder(settings.DEVICE)
    batches = DataLoader(
        PhotoFiles(paths, encoder.processor), batch_size=BATCH_SIZE, num_workers=workers
    )
    started = time.perf_counter()
    embeddings = []
    for number, pixels in enumerate(batches, start=1):
        embeddings.append(encoder.encode_pixels(pixels))
        if number % LOG_EVERY_BATCHES == 0:
            photos = number * BATCH_SIZE
            speed = photos / (time.perf_counter() - started)
            logger.info("%d/%d photos, %.0f photos/s", photos, len(paths), speed)
    index.add(np.concatenate(embeddings), [path.name for path in paths])
    logger.info("Saved %d photos in %.0f s", len(index), time.perf_counter() - started)
    return index


def main() -> None:
    """Embed all photos and save the search index."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--workers", type=int, default=0, help="processes that read photos")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    build_index(Settings(), args.workers)


if __name__ == "__main__":
    main()
