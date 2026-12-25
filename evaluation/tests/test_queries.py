import pytest

from evaluation.queries import (
    CAPTIONS_FILE,
    Query,
    build_corpus,
    check_no_leakage,
    load_captions,
    load_query_set,
    sample_query_sets,
    write_captions,
)

CAPTIONS = {f"{i}.jpg": [f"photo {i} caption {j}" for j in range(5)] for i in range(200)}


def test_ambiguous_and_blank_captions_are_never_queries():
    captions = {"a.jpg": ["Same text", "only a"], "b.jpg": ["same  TEXT", "only b", ""]}
    sets = sample_query_sets(captions, size=1)
    texts = {query.text(captions) for queries in sets.values() for query in queries}
    assert texts == {"only a", "only b"}


def test_every_photo_loses_one_caption_and_queries_lose_all_copies():
    captions = CAPTIONS | {"0.jpg": ["A dog", "a  DOG", "x", "y", "z"]}
    query = Query("0.jpg", 0)
    corpus = build_corpus(captions, [query])
    assert corpus["0.jpg"] == ["x", "y", "z"]
    assert {len(texts) for image_id, texts in corpus.items() if image_id != "0.jpg"} == {4}
    check_no_leakage(corpus, captions, [query])


def test_leaked_query_is_reported():
    with pytest.raises(ValueError, match="0.jpg"):
        check_no_leakage(CAPTIONS, CAPTIONS, [Query("0.jpg", 0)])


def test_partial_coverage_removes_whole_photos_consistently():
    corpus = build_corpus(CAPTIONS, [], caption_coverage=0.5)
    uncaptioned = {image_id for image_id, texts in corpus.items() if not texts}
    assert 70 < len(uncaptioned) < 130
    assert corpus == build_corpus(CAPTIONS, [], caption_coverage=0.5)


def test_written_captions_can_be_read_back(tmp_path):
    captions = {"a.jpg": ['Two dogs , one says "hi"', "second"]}
    write_captions(captions, tmp_path / "new" / "captions.txt")
    assert load_captions(tmp_path / "new" / "captions.txt") == captions


@pytest.mark.skipif(not CAPTIONS_FILE.exists(), reason="needs the Flickr30k captions")
def test_frozen_sets_match_the_dataset_and_do_not_leak():
    captions = load_captions()
    frozen = {split: load_query_set(split) for split in ("dev", "test")}
    assert frozen == sample_query_sets(captions)
    queries = frozen["dev"] + frozen["test"]
    assert len({query.image_id for query in queries}) == 2000
    corpus = build_corpus(captions, queries)
    check_no_leakage(corpus, captions, queries)
    assert all(corpus.values())
