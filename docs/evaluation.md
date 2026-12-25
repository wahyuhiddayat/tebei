# Search Evaluation

The evaluation decides which search components tebei keeps. It scores every
possible combination of them on the same queries, as equals. No component is
assumed to be part of the best system.

## Compared Systems

| Component | Options |
|---|---|
| BM25 | off, on |
| Image model | none, `clip` (OpenAI ViT-B/32), `laion` (LAION-2B ViT-B/32), `siglip2` (SigLIP 2 base) |
| Rocchio | off, on (needs an image model) |
| Reranker | off, on |

This gives 26 combinations. The unchanged course version, commit `fbe5760`, is
scored next to them for comparison and cannot be selected.

## Method

- **Corpus:** all 31,783 Flickr30k photos.
- **Query:** one caption of a photo. Only that photo counts as correct.
- **Leakage:** a query caption and its copies are removed from the index. Every
  other photo also loses one caption, so caption count does not reveal the target.
- **Query sets:** 1,000 development and 1,000 test queries from different photos,
  frozen in `evaluation/query_sets/`. Blank captions and captions shared by
  several photos are excluded.
- **Metrics:** Recall@1, 5, and 10, MRR@10, and p50 and p95 search time.
- **Same for every system:** queries, photos, captions, 108 candidates per
  retriever, 36 results, and library versions. Nothing is tuned. Each image model
  uses its own official preprocessing at 224 by 224 pixels.
- **Search time:** 100 queries on the CPU with 4 threads, one system at a time.
- **Excluded:** translation and Gemini expansion. They are tested separately.

Two more tests are reported but do not influence the choice: half of the photos
without captions, and finding a photo from a cropped, smaller, recompressed copy.

## Selection Rule

This rule was set before the 26 combinations were compared. The 1-second and
2-point limits are product choices.

1. Exclude systems with a p95 search time of 1 second or more.
2. Find the highest Recall@10 among the rest.
3. Keep the systems less than 2 points below it.
4. Choose the one with the fewest components, then the one with the higher score.
5. Score it once on the test queries, together with the course version.

## Commands

On a rented Linux GPU machine, from the repository root:

```bash
evaluation/run_on_gpu_machine.sh rehearse   # every job with 5 queries, finds errors early
evaluation/run_on_gpu_machine.sh compare    # the real comparison
evaluation/run_on_gpu_machine.sh final --system bm25+clip   # the selected system
```

The script installs the pinned packages, downloads the photos, and checks them
against `data/raw/photo-checksums.txt`, which
`python -m evaluation.check_photos save` creates. The code must be committed.

## Logs and Restarts

Results are saved in `evaluation/results/<version>/`:

| File | Content |
|---|---|
| `experiment.log` | phases, starts, scores, failures, and a status every 30 seconds |
| `logs/<group>-<system>.log` | full output of one run, with progress |
| `<group>/<system>.json` | scores, search times, and the rank of every query |
| `environment.json` | commit, machine, model revisions, and package versions |
| `summary.md` | tables, component effects, and the selected system |

Run the same command again after a stop or a fix. Finished runs are skipped. The
version is a fingerprint of the code that affects scores, so a fix to that code
starts a new directory and repeats every run. After a fix to the image encoding,
also delete the affected directory in `data/index/`.

The experiment stops by itself after three failed runs in a phase, if a model
finds almost nothing, or if BM25 or BM25 with CLIP no longer reach their scores
from 24 December 2026.

## Limits

- Other photos may match a query but still count as wrong. The scores compare
  systems. They do not state how often users are satisfied.
- Queries and indexed captions describe the same photos in similar words, which
  favors BM25 and the reranker. The half-caption test shows this dependence.
- The course version differs from the current code in many ways at once, so the
  gap does not show which fix caused it.
- SigLIP 2 is about 2.5 times larger than the CLIP models. A higher score means
  that it suits tebei better, not that its design is better.
- The image models were trained on web data that may include Flickr photos.
- The development queries were already used in an earlier comparison. The test
  queries give the headline result.
- The photo-copy test does not measure visual similarity.
- Search times are comparable only between runs on the same machine.
