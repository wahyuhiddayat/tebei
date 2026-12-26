import argparse
import csv
import logging
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download

from app.services.query_preparation import translate_to_english
from evaluation.metrics import bootstrap_difference, find_rank, recall_at, score_ranks
from evaluation.queries import build_corpus, load_captions, load_query_set, write_captions
from evaluation.score_system import TOP_K, load_current_search, write_json

QUERIES_FILE = Path(__file__).parent / "indonesian_queries.csv"
LOCAL_MODEL = "Helsinki-NLP/opus-mt-id-en"
LOCAL_REVISION = "9a7f1b0d0dfe0a92ba691030b01d6f23f966e7ec"
# Google refuses many requests in a row, so it only gets the first queries.
GOOGLE_QUERIES = 100
GOOGLE_PAUSE_SECONDS = 1.0

logger = logging.getLogger("compare_translation")


def load_local_translator() -> Callable[[str], str]:
    """Load the Indonesian to English model on the CPU, as a web server would use it."""
    from transformers import MarianConfig, MarianMTModel, MarianTokenizer

    tokenizer = MarianTokenizer.from_pretrained(LOCAL_MODEL, revision=LOCAL_REVISION)
    model = MarianMTModel(MarianConfig.from_pretrained(LOCAL_MODEL, revision=LOCAL_REVISION))
    # The repository has no safetensors file, and transformers refuses to open the
    # older format with this version of torch.
    weights = hf_hub_download(LOCAL_MODEL, "pytorch_model.bin", revision=LOCAL_REVISION)
    missing, _ = model.load_state_dict(torch.load(weights, weights_only=True), strict=False)
    model.tie_weights()
    unexpected = [name for name in missing if "embed_positions" not in name and "lm_head" not in name]
    if unexpected:
        raise RuntimeError(f"The translation model lacks weights: {unexpected}")
    model.eval()

    def translate(query: str) -> str:
        """Translate one Indonesian query to English."""
        with torch.inference_mode():
            tokens = model.generate(
                **tokenizer(query, return_tensors="pt", truncation=True), max_new_tokens=96
            )
        return tokenizer.decode(tokens[0], skip_special_tokens=True)

    return translate


def translate_all(translate: Callable[[str], str], queries: list[str], pause: float) -> dict:
    """Translate queries one by one.

    Returns:
        The translations, the 95th percentile of the seconds each took, and how many
        came back unchanged, which includes failed requests.
    """
    translations, seconds = [], []
    for query in queries:
        started = time.perf_counter()
        translations.append(translate(query))
        seconds.append(time.perf_counter() - started)
        time.sleep(pause)
    return {
        "translations": translations,
        "p95_seconds": round(float(np.percentile(seconds, 95)), 4),
        "unchanged": sum(after == before for after, before in zip(translations, queries)),
    }


def main() -> None:
    """Compare ways to handle Indonesian queries on one search system."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--system", required=True, help="components like siglip2")
    parser.add_argument("--index-dir", type=Path, default=Path("data/index"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--without-google", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    with open(QUERIES_FILE, newline="", encoding="utf-8") as queries_file:
        rows = list(csv.DictReader(queries_file))
    targets = [row["image_id"] for row in rows]
    if targets != [query.image_id for query in load_query_set("dev")]:
        raise RuntimeError("The Indonesian queries do not match the development queries")

    captions = load_captions()
    corpus_file = args.output.with_suffix(".captions.txt")
    held_out = load_query_set("dev") + load_query_set("test")
    write_captions(build_corpus(captions, held_out), corpus_file)
    search, _ = load_current_search(args.system, "text", corpus_file, args.index_dir, args.device)
    corpus_file.unlink()

    indonesian = [row["indonesian"] for row in rows]
    methods = {
        "english": {"translations": [row["english"] for row in rows]},
        "none": {"translations": indonesian},
        "local": translate_all(load_local_translator(), indonesian, pause=0),
    }
    if not args.without_google:
        methods["google"] = translate_all(
            translate_to_english, indonesian[:GOOGLE_QUERIES], GOOGLE_PAUSE_SECONDS
        )

    for name, method in methods.items():
        ranks = [
            find_rank(target, search(text)) for target, text in zip(targets, method["translations"])
        ]
        method |= {"ranks": ranks, "scores": score_ranks(ranks)}
        method["scores_first_100"] = score_ranks(ranks[:GOOGLE_QUERIES])
        logger.info("%s, %d queries: %s", name, len(ranks), method["scores"])
    gain, low, high = bootstrap_difference(
        methods["none"]["ranks"], methods["local"]["ranks"], lambda ranks: recall_at(ranks, 10)
    )
    logger.info("Local model against none: %+.3f recall@10, %+.3f to %+.3f", gain, low, high)
    write_json(
        {"system": args.system, "top_k": TOP_K, "local_gain": [gain, low, high], "methods": methods},
        args.output,
    )


if __name__ == "__main__":
    main()
