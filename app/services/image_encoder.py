import io
import threading

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError
from transformers import AutoImageProcessor, AutoModel, AutoTokenizer, BaseImageProcessor

from app.core.pipeline_config import IMAGE_MODELS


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
    """Embeds photos and texts with one of the models in ``IMAGE_MODELS``.

    All embeddings are L2-normalised, so their inner product is the cosine
    similarity. ``processor`` turns photos into model input and is public so that
    the index builder can run it in worker processes.
    """

    def __init__(self, model_name: str, device: str = "cpu"):
        self.model_name = model_name
        self._device = device
        self._spec = IMAGE_MODELS[model_name]
        source = {"revision": self._spec.revision, "subfolder": self._spec.subfolder}
        self._tokenizer = AutoTokenizer.from_pretrained(self._spec.repository, **source)
        # The fast processor resizes slightly differently from the original one.
        self.processor = AutoImageProcessor.from_pretrained(
            self._spec.repository, use_fast=False, **source
        )
        self._model = AutoModel.from_pretrained(self._spec.repository, **source).to(device).eval()
        # Requests run in several threads, and the tokenizer cannot be shared.
        self._lock = threading.Lock()

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        """Return one unit vector per text."""
        if self._spec.lowercase:
            texts = [text.lower() for text in texts]
        with self._lock, torch.inference_mode():
            tokens = self._tokenizer(
                texts,
                padding="max_length" if self._spec.pad_to_length else True,
                truncation=True,
                max_length=self._spec.text_length,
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
