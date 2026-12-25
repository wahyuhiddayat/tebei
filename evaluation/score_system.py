import argparse
import io
import json
import logging
import os
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
from PIL import Image

from evaluation import course_version
from evaluation.metrics import find_rank, score_ranks
from evaluation.queries import (
    Captions,
    Query,
    build_corpus,
    check_no_leakage,
    load_captions,
    load_query_set,
    write_captions,
)

TOP_K = 36  # what the web page requests
WARM_UP_QUERIES = 3
PROGRESS_STEPS = 10

Search = Callable[[str | bytes], list[str]]

logger = logging.getLogger("score_system")


def load_current_search(
    system: str, task: str, captions_file: Path, index_dir: Path, device: str
) -> tuple[Search, list[str]]:
    """Load the current code with the components that ``system`` names.

    Translation is off because the queries are English. Query expansion is off
    because it needs a key and an external service.

    Returns:
        A search function that returns image ids, and the ids of all indexed photos.
    """
    # Imported here because the course version has its own ``app`` package.
    from app.core.config import Settings
    from app.core.pipeline_config import PipelineConfig
    from app.services.image_encoder import open_image
    from app.services.search_pipeline import load_pipeline

    settings = Settings(CAPTIONS_FILE=str(captions_file), INDEX_DIR=str(index_dir), DEVICE=device)
    pipeline = load_pipeline(PipelineConfig.from_name(system), settings)

    def search(query: str | bytes) -> list[str]:
        """Return the ids of the best photos for a text or an encoded photo."""
        if task == "text":
            hits = pipeline.search_text(query, TOP_K)
        else:
            hits = pipeline.search_image(open_image(query), TOP_K)
        return [image_id for image_id, _ in hits]

    indexed_ids = pipeline.index.image_ids if pipeline.index else list(pipeline.captions.captions)
    return search, indexed_ids


def alter_photo(path: Path) -> bytes:
    """Return a photo cropped to its central 80%, halved in size, and recompressed."""
    with Image.open(path) as photo:
        width, height = photo.size
        margins = (width // 10, height // 10, width - width // 10, height - height // 10)
        cropped = photo.convert("RGB").crop(margins)
    altered = io.BytesIO()
    cropped.resize((cropped.width // 2, cropped.height // 2)).save(altered, "JPEG", quality=75)
    return altered.getvalue()


def run_queries(
    search: Search, queries: list[Query], query_input: Callable[[Query], str | bytes]
) -> tuple[list[int | None], list[float]]:
    """Search every query and log the progress and the score so far.

    Returns:
        The rank of each target photo and the seconds each search took.
    """
    # The first searches are slower while libraries allocate memory.
    for query in queries[-WARM_UP_QUERIES:]:
        search(query_input(query))
    ranks, seconds = [], []
    log_every = max(1, len(queries) // PROGRESS_STEPS)
    for position, query in enumerate(queries, start=1):
        searched = query_input(query)
        started = time.perf_counter()
        ranked_ids = search(searched)
        seconds.append(time.perf_counter() - started)
        ranks.append(find_rank(query.image_id, ranked_ids))
        if position % log_every == 0:
            logger.info(
                "%d/%d queries, recall@10 so far %.3f, %.0f ms per query",
                position,
                len(queries),
                score_ranks(ranks)["recall@10"],
                1000 * np.mean(seconds),
            )
    return ranks, seconds


def score_by_caption(
    queries: list[Query], ranks: list[int | None], corpus: Captions
) -> dict[str, dict]:
    """Score queries separately by whether their target photo still has captions."""
    groups: dict[str, list[int | None]] = {"captioned": [], "uncaptioned": []}
    for query, rank in zip(queries, ranks):
        groups["captioned" if corpus[query.image_id] else "uncaptioned"].append(rank)
    return {
        name: {"queries": len(group)} | score_ranks(group)
        for name, group in groups.items()
        if group
    }


def write_json(content: dict, path: Path) -> None:
    """Write a file in one step, so that an interrupted run never leaves half a result."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps(content, indent=1) + "\n", encoding="utf-8")
    os.replace(partial, path)


def main() -> None:
    """Score one search system on a frozen query set and save the rank of every query."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--system", required=True, help="'course' or components like bm25+clip")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--index-dir", type=Path, required=True)
    parser.add_argument("--images-dir", type=Path, default=Path("data/raw/Images"))
    parser.add_argument("--task", choices=["text", "image"], default="text")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--caption-coverage", type=float, default=1.0)
    parser.add_argument("--limit", type=int, help="score only the first queries")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--commit", help="commit of the scored code, saved with the result")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    captions = load_captions()
    held_out = load_query_set("dev") + load_query_set("test")
    corpus = build_corpus(captions, held_out, args.caption_coverage)
    corpus_file = args.output.with_suffix(".captions.txt")
    write_captions(corpus, corpus_file)
    check_no_leakage(load_captions(corpus_file), captions, held_out)

    started = time.perf_counter()
    if args.system == course_version.NAME:
        search, indexed_ids = course_version.load_search(
            args.task, corpus_file, args.index_dir, TOP_K
        )
    else:
        search, indexed_ids = load_current_search(
            args.system, args.task, corpus_file, args.index_dir, args.device
        )
    corpus_file.unlink()
    logger.info("Loaded %s in %.1f s", args.system, time.perf_counter() - started)
    if args.caption_coverage == 1.0 and set(indexed_ids) != set(corpus):
        raise RuntimeError(f"The index has {len(indexed_ids)} photos, expected {len(corpus)}")

    queries = load_query_set(args.split)[: args.limit]

    def query_input(query: Query) -> str | bytes:
        """Return the caption or the altered photo that is searched for."""
        if args.task == "image":
            return alter_photo(args.images_dir / query.image_id)
        return query.text(captions)

    ranks, seconds = run_queries(search, queries, query_input)
    scores = score_ranks(ranks)
    write_json(
        {
            "system": args.system,
            "commit": args.commit,
            "task": args.task,
            "split": args.split,
            "caption_coverage": args.caption_coverage,
            "top_k": TOP_K,
            "device": args.device,
            "threads": os.environ.get("OMP_NUM_THREADS"),
            "scores": scores,
            "scores_by_caption": score_by_caption(queries, ranks, corpus),
            "seconds": {f"p{q}": round(float(np.percentile(seconds, q)), 4) for q in (50, 95)},
            "ranks": {query.image_id: rank for query, rank in zip(queries, ranks)},
        },
        args.output,
    )
    logger.info("Finished: %s", scores)


if __name__ == "__main__":
    main()
