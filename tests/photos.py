import io

import numpy as np
from PIL import Image

Color = tuple[int, int, int]


def color_of(number: int) -> Color:
    """Return a colour that differs clearly between the photos of a test dataset."""
    return ((200 + number * 67) % 256, (40 + number * 101) % 256, (40 + number * 29) % 256)


def png(color: Color) -> bytes:
    """Return a one-colour PNG photo."""
    photo = io.BytesIO()
    Image.new("RGB", (16, 16), color).save(photo, "PNG")
    return photo.getvalue()


def unit_rows(vectors: list[np.ndarray]) -> np.ndarray:
    """Return the vectors as float32 rows of length one."""
    rows = np.array(vectors, dtype=np.float32)
    return rows / np.linalg.norm(rows, axis=1, keepdims=True)


class FakeImageEncoder:
    """Stands in for an image model. Photos become their pixels, and texts a hash.

    ``texts`` records every text, so that tests can count the calls.
    """

    def __init__(self):
        self.texts: list[str] = []

    def encode_images(self, images):
        """Return one unit vector per photo."""
        return unit_rows([np.asarray(p.resize((4, 4)), dtype=float).ravel() - 100 for p in images])

    def encode_texts(self, texts):
        """Return one unit vector per text."""
        self.texts.extend(texts)
        return unit_rows([np.random.default_rng(sum(map(ord, t))).normal(size=48) for t in texts])
