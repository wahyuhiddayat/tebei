import numpy as np

from app.services.image_index import Hits, ImageIndex

RRF_K = 60

# Rocchio feedback weights
ALPHA = 1.0           # weight of the original query
BETA = 0.75           # weight of the closest photos
GAMMA = 0.15          # weight of the least similar photos
FEEDBACK_PHOTOS = 10  # number of photos used on each side


def fuse_rankings(rankings: list[Hits]) -> Hits:
    """Merge ranked lists with Reciprocal Rank Fusion.

    A photo scores ``1 / (RRF_K + rank)`` in every list that contains it. Equal
    scores keep the order in which the lists introduce the photos.
    """
    scores: dict[str, float] = {}
    for hits in rankings:
        for rank, (image_id, _) in enumerate(hits, start=1):
            scores[image_id] = scores.get(image_id, 0.0) + 1.0 / (RRF_K + rank)
    return sorted(scores.items(), key=lambda hit: hit[1], reverse=True)


def refine_with_feedback(embedding: np.ndarray, index: ImageIndex) -> np.ndarray:
    """Move a query towards its closest photos and away from the least similar ones.

    This is Rocchio pseudo-relevance feedback. For inner product, the least
    similar photos are the ones closest to the negated query.
    """
    if not len(index):
        return embedding
    closest = index.centroid(embedding, FEEDBACK_PHOTOS)
    farthest = index.centroid(-embedding, FEEDBACK_PHOTOS)
    refined = ALPHA * embedding + BETA * closest - GAMMA * farthest
    return (refined / np.linalg.norm(refined)).astype(np.float32)
