import io
import threading

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError
from transformers import AutoImageProcessor, AutoModel, AutoTokenizer, BaseImageProcessor

IMAGE_MODEL = "google/siglip2-base-patch16-224"
IMAGE_MODEL_REVISION = "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2"
TEXT_LENGTH = 64  # tokens


class InvalidImageError(ValueError):
    """Raised when uploaded bytes cannot be read as an image."""


def open_image(image_bytes: bytes) -> Image.Image:
    """Decode image bytes into RGB.

    Raises:
        InvalidImageError: if the bytes are not a complete, readable image.
    """
    try:
        return Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError) as error:
        raise InvalidImageError("The file could not be read as an image") from error


def preprocess(processor: BaseImageProcessor, images: list[Image.Image]) -> torch.Tensor:
    """Resize and normalise photos the way the model of ``processor`` expects."""
    return processor(images=images, return_tensors="pt")["pixel_values"]


class ImageEncoder:
    """Embeds photos and texts into one space with SigLIP 2.

    All embeddings are L2-normalised, so their inner product is the cosine
    similarity. ``processor`` turns photos into model input and is public so that
    the index builder can run it in worker processes.
    """

    def __init__(self, device: str = "cpu"):
        self._device = device
        source = {"revision": IMAGE_MODEL_REVISION}
        self._tokenizer = AutoTokenizer.from_pretrained(IMAGE_MODEL, **source)
        # The fast processor resizes slightly differently from the original one.
        self.processor = AutoImageProcessor.from_pretrained(IMAGE_MODEL, use_fast=False, **source)
        self._model = AutoModel.from_pretrained(IMAGE_MODEL, **source).to(device).eval()
        # Requests run in several threads, and the tokenizer cannot be shared.
        self._lock = threading.Lock()

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        """Return one unit vector per text."""
        with self._lock, torch.inference_mode():
            tokens = self._tokenizer(
                # SigLIP 2 was trained on lowercase texts, all padded to this length.
                [text.lower() for text in texts],
                padding="max_length",
                truncation=True,
                max_length=TEXT_LENGTH,
                return_tensors="pt",
            )
            return self._normalise(self._model.get_text_features(**tokens.to(self._device)))

    def encode_images(self, images: list[Image.Image]) -> np.ndarray:
        """Return one unit vector per RGB photo."""
        return self.encode_pixels(preprocess(self.processor, images))

    def encode_pixels(self, pixels: torch.Tensor) -> np.ndarray:
        """Return one unit vector per preprocessed photo."""
        with self._lock, torch.inference_mode():
            return self._normalise(self._model.get_image_features(pixels.to(self._device)))

    @staticmethod
    def _normalise(features: torch.Tensor) -> np.ndarray:
        """Scale each row to unit length and move it to a float32 array."""
        return torch.nn.functional.normalize(features, dim=-1).float().cpu().numpy()
