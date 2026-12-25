import pytest

from evaluation.metrics import bootstrap_difference, find_rank, mrr_at, recall_at


def test_find_rank_is_one_based_and_none_when_missing():
    assert find_rank("b", ["a", "b"]) == 2
    assert find_rank("c", ["a", "b"]) is None


def test_scores_count_missing_and_late_targets_as_failures():
    ranks = [1, 2, 11, None]
    assert recall_at(ranks, 1) == 0.25
    assert recall_at(ranks, 10) == 0.5
    assert mrr_at(ranks, 10) == pytest.approx(0.375)


def test_bootstrap_interval_excludes_zero_only_for_a_real_gain():
    first = lambda ranks: recall_at(ranks, 1)  # noqa: E731
    assert bootstrap_difference([1, None] * 50, [1, None] * 50, first) == (0, 0, 0)
    gain, low, high = bootstrap_difference([None] * 60 + [1] * 40, [1] * 100, first)
    assert gain == pytest.approx(0.6)
    assert 0 < low < gain < high
