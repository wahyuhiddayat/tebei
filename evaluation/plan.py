import itertools
import sys
from dataclasses import dataclass

from app.core.pipeline_config import IMAGE_MODELS, PipelineConfig

# The limit of one thread on macOS avoids a crash, see app/__init__.py.
TIMED_THREADS = "1" if sys.platform == "darwin" else "4"
QUALITY_THREADS = "1" if sys.platform == "darwin" else "2"


@dataclass(frozen=True)
class RunGroup:
    """Settings shared by all runs that are compared with each other.

    Attributes:
        task: ``text`` searches with a caption, ``image`` with an altered photo.
        split: which frozen query set is used.
        caption_coverage: share of photos that keep their captions.
        limit: number of queries, or all of them.
        timed: measure search time on the CPU, one run at a time.
    """

    task: str = "text"
    split: str = "dev"
    caption_coverage: float = 1.0
    limit: int | None = None
    timed: bool = False


GROUPS = {
    "smoke": RunGroup(limit=20),
    "text": RunGroup(),
    "half-captions": RunGroup(caption_coverage=0.5),
    "image": RunGroup(task="image", limit=200),
    "latency": RunGroup(limit=100, timed=True),
    "test": RunGroup(split="test"),
    "test-latency": RunGroup(split="test", limit=100, timed=True),
}


def all_configurations() -> list[PipelineConfig]:
    """Return every combination of components that can work together."""
    configurations = []
    for bm25, model, rocchio, reranker in itertools.product(
        (True, False), (None, *IMAGE_MODELS), (False, True), (False, True)
    ):
        if (bm25 or model) and (model or not rocchio):
            configurations.append(PipelineConfig(bm25, model, rocchio, reranker))
    return configurations


def image_configurations() -> list[PipelineConfig]:
    """Return the configurations that differ when searching with a photo."""
    return [
        config for config in all_configurations() if not config.bm25 and not config.reranker
    ]
