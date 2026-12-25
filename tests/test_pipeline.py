import numpy as np
import pytest

from app.core.config import Settings
from app.core.pipeline_config import PipelineConfig
from app.services import image_encoder, search_pipeline
from app.services.image_index import ImageIndex
from app.services.ranking import fuse_rankings
from app.services.reranker import Reranker
from app.services.suggestions import PatriciaTrie


def ids(hits):
    """Return the image ids of ranked hits."""
    return [image_id for image_id, _ in hits]


def test_example_environment_file_is_valid():
    assert Settings(_env_file=".env.example").MAX_UPLOAD_SIZE > 0


@pytest.mark.parametrize("name", ["bm25", "siglip2+reranker", "bm25+laion+rocchio+reranker"])
def test_configuration_name_round_trip(name):
    assert PipelineConfig.from_name(name).name == name


@pytest.mark.parametrize("name", ["rocchio", "reranker", "bm25+rocchio", "clip+laion", "bm52"])
def test_impossible_configurations_are_refused(name):
    with pytest.raises(ValueError):
        PipelineConfig.from_name(name)


def test_bm25_alone_returns_only_photos_with_a_matching_caption(make_pipeline):
    assert ids(make_pipeline("bm25").search_text("SOFA!")) == ["cat.png"]


def test_image_model_alone_keeps_the_similarity_order(make_pipeline):
    pipeline = make_pipeline("clip")
    expected = pipeline.index.search(pipeline.encoder.encode_texts(["sofa"]), 3)
    assert ids(pipeline.search_text("sofa")) == ids(expected)


def test_rocchio_changes_the_scores_of_a_photo_search(make_pipeline, settings):
    photo = image_encoder.open_image(open(f"{settings.IMAGES_DIR}/cat.png", "rb").read())
    plain = make_pipeline("clip").search_image(photo)
    refined = make_pipeline("clip+rocchio").search_image(photo)
    assert plain[0] == ("cat.png", pytest.approx(1))
    assert refined[0][0] == "cat.png"
    assert refined[0][1] < plain[0][1]


def test_reranker_order_is_used_only_when_a_caption_answers_the_query(make_pipeline):
    fused, reranked = make_pipeline("bm25+clip"), make_pipeline("bm25+clip+reranker")
    assert reranked.search_text("red car")[0] == ("car.png", 1.0)
    assert reranked.search_text("unrelated") == fused.search_text("unrelated")


def test_fusion_prefers_photos_found_by_both_retrievers():
    fused = fuse_rankings([[("a", 0.9), ("b", 0.8)], [("b", 7.0), ("c", 1.0)]])
    assert ids(fused) == ["b", "a", "c"]


def test_equal_bm25_scores_keep_the_caption_order(make_pipeline):
    hits = make_pipeline("bm25").captions.search("animal", 3)
    assert ids(hits) == ["dog.png", "cat.png"]
    assert hits[0][1] == hits[1][1]


def test_generated_descriptions_change_the_query(make_pipeline):
    pipeline = make_pipeline("clip")
    plain = pipeline.search_text("sofa")
    pipeline.describe = lambda query: ["a grey couch"]
    assert pipeline.search_text("sofa") != plain


def test_search_works_before_an_index_is_built(settings, make_pipeline):
    pipeline = make_pipeline("bm25+clip+rocchio")
    pipeline.index = ImageIndex.load(settings.INDEX_DIR, "siglip2")
    assert ids(pipeline.search_text("sofa")) == ["cat.png"]


def test_index_of_another_model_is_refused(settings, tmp_path):
    index = ImageIndex(tmp_path / "index" / "clip", "laion")
    index.add(np.eye(2, dtype=np.float32), ["a", "b"])
    with pytest.raises(RuntimeError, match="build_index --model clip"):
        ImageIndex.load(settings.INDEX_DIR, "clip")


def test_reranker_reads_every_caption():
    reranker = Reranker.__new__(Reranker)
    reranker._lock = image_encoder.threading.Lock()

    class SharedWords:
        """Stands in for the cross-encoder and counts shared words."""

        def predict(self, pairs):
            """Return one logit per pair."""
            return np.array([len(set(q.split()) & set(p.split())) for q, p in pairs]) - 1.0

    reranker._model = SharedWords()
    hits = reranker.rerank("sofa", [("a", 0), ("b", 0)], {"a": ["road"], "b": ["cat", "sofa"]})
    assert ids(hits) == ["b", "a"]
    assert hits[0][1] == 0.5


def test_siglip_texts_are_lowercased_and_padded_to_the_trained_length(monkeypatch):
    calls = []

    class RecordingTokenizer:
        """Records how it is called and then stops the encoder."""

        def __call__(self, texts, **options):
            calls.append((texts, options))
            raise InterruptedError

    for loader in ("AutoTokenizer", "AutoImageProcessor", "AutoModel"):
        monkeypatch.setattr(image_encoder, loader, FakeLoader(RecordingTokenizer()))
    for model in ("siglip2", "clip"):
        with pytest.raises(InterruptedError):
            image_encoder.ImageEncoder(model).encode_texts(["A Dog"])
    (siglip_texts, siglip), (clip_texts, clip) = calls
    assert siglip_texts == ["a dog"]
    assert (siglip["padding"], siglip["max_length"]) == ("max_length", 64)
    assert clip_texts == ["A Dog"]
    assert (clip["padding"], clip["max_length"], clip["truncation"]) == (True, 77, True)


class FakeLoader:
    """Stands in for a ``from_pretrained`` class and returns a prepared object."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def from_pretrained(self, *_, **__):
        """Return the tokenizer, or itself where a model is expected."""
        return self if self.tokenizer is None else self._with_model_methods()

    def _with_model_methods(self):
        """Give the tokenizer the methods that the encoder calls on a model."""
        self.tokenizer.to = lambda device: self.tokenizer
        self.tokenizer.eval = lambda: self.tokenizer
        return self.tokenizer


def test_app_pipeline_uses_translation_and_gemini_only_with_a_key(settings, monkeypatch):
    monkeypatch.setattr(search_pipeline, "ImageEncoder", lambda *_: None)
    monkeypatch.setattr(search_pipeline, "Reranker", lambda *_: None)
    assert search_pipeline.load_app_pipeline(settings).describe is None
    settings.GEMINI_API_KEY = "key"
    pipeline = search_pipeline.load_app_pipeline(settings)
    assert pipeline.describe is not None
    assert pipeline.translate is search_pipeline.translate_to_english


def test_autocomplete_returns_every_term_once():
    trie = PatriciaTrie()
    for term in ["holding", "holds", "hold", "holding hands"]:
        trie.insert(term)
    assert sorted(trie.search("hold")) == ["hold", "holding", "holding hands", "holds"]
