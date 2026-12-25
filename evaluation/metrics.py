from collections.abc import Callable, Sequence

import numpy as np

Ranks = Sequence[int | None]


def find_rank(target_id: str, ranked_ids: Sequence[str]) -> int | None:
    """Return the 1-based position of ``target_id``, or None when it is missing."""
    try:
        return list(ranked_ids).index(target_id) + 1
    except ValueError:
        return None


def recall_at(ranks: Ranks, cutoff: int) -> float:
    """Return the share of queries whose target appears within ``cutoff`` results."""
    return float(np.mean([rank is not None and rank <= cutoff for rank in ranks]))


def mrr_at(ranks: Ranks, cutoff: int) -> float:
    """Return the mean reciprocal rank, scoring targets beyond ``cutoff`` as zero."""
    return float(np.mean([1 / rank if rank and rank <= cutoff else 0 for rank in ranks]))


def score_ranks(ranks: Ranks) -> dict[str, float]:
    """Return recall at 1, 5, and 10 and the mean reciprocal rank at 10."""
    scores = {f"recall@{cutoff}": recall_at(ranks, cutoff) for cutoff in (1, 5, 10)}
    return {name: round(score, 4) for name, score in (scores | {"mrr@10": mrr_at(ranks, 10)}).items()}


def bootstrap_difference(
    baseline: Ranks,
    candidate: Ranks,
    metric: Callable[[Ranks], float],
    samples: int = 2000,
    seed: int = 13,
) -> tuple[float, float, float]:
    """Compare two runs over the same queries with a paired bootstrap.

    Returns:
        The gain of ``candidate`` over ``baseline`` and its 95% interval bounds.

    Raises:
        ValueError: if the runs do not cover the same number of queries.
    """
    if len(baseline) != len(candidate):
        raise ValueError("Both runs must cover the same queries")
    rng = np.random.default_rng(seed)
    gains = []
    for _ in range(samples):
        chosen = rng.integers(0, len(baseline), len(baseline))
        gains.append(
            metric([candidate[i] for i in chosen]) - metric([baseline[i] for i in chosen])
        )
    low, high = np.percentile(gains, [2.5, 97.5])
    return metric(candidate) - metric(baseline), float(low), float(high)
