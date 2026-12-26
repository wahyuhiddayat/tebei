import argparse
import csv
import json
import logging
import tempfile
import time
from pathlib import Path

import numpy as np

from app.core.config import Settings
from app.services.caption_store import CaptionStore
from app.services.search_pipeline import load_pipeline
from evaluation.metrics import bootstrap_difference, find_rank, recall_at, score_ranks
from evaluation.queries import (
    build_corpus,
    check_no_leakage,
    load_captions,
    load_query_set,
    write_captions,
)

TOP_K = 36  # what the web page requests
WARM_UP_QUERIES = 3
PROGRESS_STEPS = 10
INDONESIAN_QUERIES_FILE = Path(__file__).parent / "indonesian_queries.csv"

logger = logging.getLogger("score_search")


def load_indonesian_queries() -> dict[str, str]:
    """Return the Indonesian version of every development query by photo."""
    with open(INDONESIAN_QUERIES_FILE, newline="", encoding="utf-8") as queries_file:
        return {row["image_id"]: row["indonesian"] for row in csv.DictReader(queries_file)}


def compare_with(baseline_file: Path, ranks: dict[str, int | None]) -> None:
    """Log the change in Recall@10 against an earlier result on the same queries."""
    baseline = json.loads(baseline_file.read_text(encoding="utf-8"))["ranks"]
    shared = [image_id for image_id in ranks if image_id in baseline]
    before = [baseline[image_id] for image_id in shared]
    after = [ranks[image_id] for image_id in shared]
    gain, low, high = bootstrap_difference(before, after, lambda values: recall_at(values, 10))
    changed = sum(old != new for old, new in zip(before, after))
    logger.info("%d of %d ranks differ from %s", changed, len(shared), baseline_file)
    logger.info("Recall@10 change %+.3f, 95%% interval %+.3f to %+.3f", gain, low, high)


def main() -> None:
    """Score the text search of the app on a frozen query set."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--indonesian", action="store_true", help="only for the dev queries")
    parser.add_argument("--limit", type=int, help="score only the first queries")
    parser.add_argument("--baseline", type=Path, help="earlier result to compare with")
    parser.add_argument("--output", type=Path, help="where to save the rank of every query")
    args = parser.parse_args()
    if args.indonesian and args.split != "dev":
        parser.error("--indonesian needs --split dev")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    captions = load_captions()
    held_out = load_query_set("dev") + load_query_set("test")
    corpus = build_corpus(captions, held_out)
    check_no_leakage(corpus, captions, held_out)
    with tempfile.TemporaryDirectory() as directory:
        corpus_file = Path(directory) / "captions.txt"
        write_captions(corpus, corpus_file)
        # Query expansion needs a key and an external service, so it is not scored.
        pipeline = load_pipeline(Settings(GEMINI_API_KEY=""), CaptionStore(corpus_file))

    queries = {query.image_id: query.text(captions) for query in load_query_set(args.split)}
    if args.indonesian:
        queries = load_indonesian_queries()
    queries = dict(list(queries.items())[: args.limit])
    # The first searches are slower while libraries allocate memory.
    for text in list(queries.values())[-WARM_UP_QUERIES:]:
        pipeline.search_text(text, TOP_K)

    ranks, seconds = {}, []
    log_every = max(1, len(queries) // PROGRESS_STEPS)
    for position, (image_id, text) in enumerate(queries.items(), start=1):
        started = time.perf_counter()
        matches = pipeline.search_text(text, TOP_K)
        seconds.append(time.perf_counter() - started)
        ranks[image_id] = find_rank(image_id, [match.image_id for match in matches])
        if position % log_every == 0:
            logger.info("%d/%d queries", position, len(queries))

    scores = score_ranks(list(ranks.values()))
    timing = {f"p{q}": round(float(np.percentile(seconds, q)), 4) for q in (50, 95)}
    logger.info("Scores: %s, seconds: %s", scores, timing)
    if args.baseline:
        compare_with(args.baseline, ranks)
    if args.output:
        report = {"split": args.split, "indonesian": args.indonesian, "scores": scores}
        args.output.write_text(
            json.dumps(report | {"seconds": timing, "ranks": ranks}, indent=1) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
