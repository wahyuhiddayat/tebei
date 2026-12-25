from huggingface_hub import snapshot_download

from app.core.pipeline_config import IMAGE_MODELS
from app.services.reranker import MODEL_NAME, MODEL_REVISION

# The course version loads these names without a fixed revision.
COURSE_MODELS = ["sentence-transformers/clip-ViT-B-32", "cross-encoder/ms-marco-MiniLM-L-6-v2"]
# Other formats of the same weights.
UNUSED_FILES = ["*.bin", "*.h5", "*.msgpack", "onnx/*", "openvino/*"]


def main() -> None:
    """Download every model of the experiment, so that the runs work offline."""
    models = [(model.repository, model.revision) for model in IMAGE_MODELS.values()]
    models += [(MODEL_NAME, MODEL_REVISION)] + [(name, "main") for name in COURSE_MODELS]
    for repository, revision in models:
        snapshot_download(repository, revision=revision, ignore_patterns=UNUSED_FILES)
        print(f"Downloaded {repository} at {revision}", flush=True)


if __name__ == "__main__":
    main()
