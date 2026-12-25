import argparse
import csv
import hashlib
import json
import random
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

CAPTIONS_FILE = Path("data/raw/captions.txt")
QUERY_SET_DIR = Path(__file__).parent / "query_sets"
SEED = 13
SET_SIZE = 1000

Captions = dict[str, list[str]]


@dataclass(frozen=True)
class Query:
    """A caption used as a query, whose only relevant result is its own image."""

    image_id: str
    caption_index: int

    def text(self, captions: Captions) -> str:
        """Return the query text from the complete, unfiltered captions."""
        return captions[self.image_id][self.caption_index]


def _normalise(text: str) -> str:
    """Reduce a caption to a form in which trivial copies compare equal."""
    return " ".join(text.lower().split())


def load_captions(path: Path = CAPTIONS_FILE) -> Captions:
    """Read the caption file into a list of captions per image, in file order."""
    captions: Captions = {}
    with open(path, newline="", encoding="utf-8") as captions_file:
        rows = csv.reader(captions_file)
        next(rows)
        for image_id, text in rows:
            captions.setdefault(image_id.strip(), []).append(text.strip())
    return captions


def sample_query_sets(
    captions: Captions, size: int = SET_SIZE, seed: int = SEED
) -> dict[str, list[Query]]:
    """Sample development and test queries from disjoint images.

    Captions that are empty or shared by several images are never chosen,
    because they do not identify a single relevant image.
    """
    owners = Counter(
        text for texts in captions.values() for text in {_normalise(caption) for caption in texts}
    )
    eligible = {
        image_id: [
            index
            for index, caption in enumerate(texts)
            if _normalise(caption) and owners[_normalise(caption)] == 1
        ]
        for image_id, texts in captions.items()
    }
    rng = random.Random(seed)
    images = rng.sample(sorted(i for i, indexes in eligible.items() if indexes), size * 2)
    queries = [Query(image_id, rng.choice(eligible[image_id])) for image_id in images]
    return {"dev": queries[:size], "test": queries[size:]}


def _stable_number(purpose: str, image_id: str) -> int:
    """Return a number that depends only on the seed, the purpose, and the image."""
    return int(hashlib.sha256(f"{SEED}:{purpose}:{image_id}".encode()).hexdigest(), 16)


def build_corpus(
    captions: Captions, queries: Iterable[Query], caption_coverage: float = 1.0
) -> Captions:
    """Return the captions a system may index.

    Every image loses one caption, so a missing caption does not reveal which
    images are targets. A query image loses its query and any copies of it.

    Args:
        captions: all captions per image.
        queries: the development and test queries.
        caption_coverage: share of images that keep captions. The others keep none.
    """
    query_index = {query.image_id: query.caption_index for query in queries}
    corpus = {}
    for image_id, texts in captions.items():
        if _stable_number("coverage", image_id) % 1000 >= caption_coverage * 1000:
            corpus[image_id] = []
            continue
        fallback = _stable_number("held-out", image_id) % len(texts)
        held_out = _normalise(texts[query_index.get(image_id, fallback)])
        corpus[image_id] = [text for text in texts if text and _normalise(text) != held_out]
    return corpus


def check_no_leakage(corpus: Captions, captions: Captions, queries: Iterable[Query]) -> None:
    """Verify that no image in ``corpus`` still carries the query written for it.

    Raises:
        ValueError: naming the images whose query text is still indexed.
    """
    leaked = [
        query.image_id
        for query in queries
        if _normalise(query.text(captions)) in map(_normalise, corpus.get(query.image_id, []))
    ]
    if leaked:
        raise ValueError(f"Query text is still indexed for {len(leaked)} images: {leaked[:5]}")


def write_captions(captions: Captions, path: Path) -> None:
    """Write captions in the format the app reads at startup."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as captions_file:
        writer = csv.writer(captions_file)
        writer.writerow(["image", "caption"])
        for image_id, texts in captions.items():
            writer.writerows([image_id, text] for text in texts)


def load_query_set(split: str) -> list[Query]:
    """Load the frozen ``dev`` or ``test`` queries."""
    with open(QUERY_SET_DIR / f"flickr30k-{split}.json", encoding="utf-8") as query_file:
        return [Query(**entry) for entry in json.load(query_file)]


def main() -> None:
    """Write the frozen query sets. Existing sets are never overwritten."""
    argparse.ArgumentParser(description=main.__doc__).parse_args()
    QUERY_SET_DIR.mkdir(exist_ok=True)
    for split, queries in sample_query_sets(load_captions()).items():
        with open(QUERY_SET_DIR / f"flickr30k-{split}.json", "x", encoding="utf-8") as query_file:
            json.dump([asdict(query) for query in queries], query_file, indent=1)
            query_file.write("\n")


if __name__ == "__main__":
    main()
