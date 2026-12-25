from dataclasses import dataclass


@dataclass(frozen=True)
class ImageModel:
    """A pretrained model that embeds photos and texts into one space.

    Attributes:
        repository: model name on Hugging Face.
        revision: exact commit, so that every machine loads the same weights.
        subfolder: folder of the weights inside the repository.
        text_length: longest text in tokens. Longer texts are cut.
        pad_to_length: pad every text to ``text_length``, as SigLIP was trained.
        lowercase: lowercase texts first, as SigLIP 2 was trained.
    """

    repository: str
    revision: str
    subfolder: str = ""
    text_length: int = 77
    pad_to_length: bool = False
    lowercase: bool = False


IMAGE_MODELS = {
    "clip": ImageModel(
        "sentence-transformers/clip-ViT-B-32",
        "327ab6726d33c0e22f920c83f2ff9e4bd38ca37f",
        subfolder="0_CLIPModel",
    ),
    "laion": ImageModel(
        "laion/CLIP-ViT-B-32-laion2B-s34B-b79K",
        "1a25a446712ba5ee05982a381eed697ef9b435cf",
    ),
    "siglip2": ImageModel(
        "google/siglip2-base-patch16-224",
        "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2",
        text_length=64,
        pad_to_length=True,
        lowercase=True,
    ),
}


@dataclass(frozen=True)
class PipelineConfig:
    """The components that one search system uses.

    Raises:
        ValueError: if the components cannot work together.
    """

    bm25: bool = True
    image_model: str | None = "clip"
    rocchio: bool = True
    reranker: bool = True

    def __post_init__(self):
        if self.image_model is not None and self.image_model not in IMAGE_MODELS:
            raise ValueError(f"Unknown image model: {self.image_model}")
        if not self.bm25 and self.image_model is None:
            raise ValueError("A pipeline needs BM25 or an image model to find candidates")
        if self.rocchio and self.image_model is None:
            raise ValueError("Rocchio refines image-model queries, so it needs an image model")

    @property
    def components(self) -> list[str]:
        """Return the names of the active components, in processing order."""
        optional = [
            ("bm25", self.bm25),
            (self.image_model, self.image_model),
            ("rocchio", self.rocchio),
            ("reranker", self.reranker),
        ]
        return [name for name, active in optional if active]

    @property
    def name(self) -> str:
        """Return a readable name such as ``bm25+clip+rocchio``."""
        return "+".join(self.components)

    @classmethod
    def from_name(cls, name: str) -> "PipelineConfig":
        """Build the configuration that ``name`` describes.

        Raises:
            ValueError: if the name has unknown or several image models.
        """
        components = set(name.split("+"))
        models = components - {"bm25", "rocchio", "reranker"}
        if len(models) > 1:
            raise ValueError(f"Expected one image model, found: {sorted(models)}")
        return cls(
            bm25="bm25" in components,
            image_model=next(iter(models), None),
            rocchio="rocchio" in components,
            reranker="reranker" in components,
        )
