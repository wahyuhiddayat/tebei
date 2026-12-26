# Search Evaluation

The evaluation decided which search components tebei keeps. It scored every
possible combination of them on the same queries, as equals. No component was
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

## Results

[summary.md](../evaluation/results/59681c23/summary.md) has all tables. The JSON
files next to it hold the scores, search times, and rank of every query, and
`environment.json` holds the machine and package versions.

The rule selected SigLIP 2 alone. On the test queries it reached 74.8% Recall@10,
against 47.7% for the course version.

## Indonesian Queries

The 1,000 development queries were translated to Indonesian by an AI model and
revised by hand (`evaluation/indonesian_queries.csv`). With SigLIP 2:

| Query | Recall@1 | Recall@10 |
|---|---|---|
| Original English | 39.2% | 71.0% |
| Indonesian, translated by `opus-mt-id-en` | 31.4% | 61.4% |
| Indonesian, not translated | 22.7% | 52.0% |

The local model adds 9.4 points (95% interval 6.5 to 12.3) and takes up to 0.55
seconds per query (p95, 4 CPU threads). Google Translate refused all 100 requests,
so its quality could not be measured.

## Repeating the Comparison

The removed components and the comparison tools are in commit `5194071`. Its
`docs/evaluation.md` explains how to run them on a rented GPU machine:

```bash
git checkout 5194071
```

The current code can be scored on the same queries:

```bash
python -m evaluation.score_search --baseline evaluation/results/59681c23/text/siglip2.json
python -m evaluation.score_search --indonesian
```

After the cleanup, all 1,000 English development queries and the first 200
Indonesian ones returned the target photo at the same rank as in the comparison.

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
