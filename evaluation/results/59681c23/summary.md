# Search results of code version 59681c23

## Development queries

Selected by the fixed rule: **siglip2**.

- siglip2 against course: +26.3 points Recall@10, 95% interval +22.5 to +29.9.
- bm25+siglip2 against siglip2: +0.0 points Recall@10, 95% interval -2.8 to +2.8.

| System | R@1 | R@5 | R@10 | MRR@10 | p50 | p95 | R@10, half captioned |
| --- | --- | --- | --- | --- | --- | --- | --- |
| bm25+siglip2 | 39.8% | 61.9% | 71.0% | 0.494 | 0.21 s | 0.29 s | 54.0% |
| **siglip2** | 39.2% | 63.1% | 71.0% | 0.493 | 0.09 s | 0.09 s | 71.0% |
| siglip2+reranker | 42.0% | 61.4% | 70.8% | 0.506 | 1.79 s | 2.14 s | 42.3% |
| bm25+siglip2+rocchio | 36.9% | 60.7% | 70.0% | 0.471 | 0.20 s | 0.28 s | 51.2% |
| siglip2+rocchio+reranker | 41.5% | 60.9% | 69.6% | 0.499 | 1.74 s | 2.15 s | 40.3% |
| laion+reranker | 40.2% | 59.8% | 68.8% | 0.489 | 1.70 s | 2.13 s | 39.8% |
| siglip2+rocchio | 33.6% | 56.9% | 67.9% | 0.437 | 0.09 s | 0.10 s | 67.9% |
| bm25+laion+reranker | 39.5% | 57.8% | 67.5% | 0.476 | 3.37 s | 4.36 s | 39.9% |
| bm25+laion+rocchio+reranker | 39.4% | 57.9% | 67.5% | 0.476 | 3.19 s | 4.22 s | 40.0% |
| bm25+siglip2+reranker | 39.4% | 57.8% | 67.3% | 0.475 | 3.36 s | 4.29 s | 40.5% |
| bm25+clip+reranker | 39.4% | 57.8% | 66.9% | 0.475 | 3.33 s | 4.21 s | 39.9% |
| bm25+clip+rocchio+reranker | 39.4% | 57.7% | 66.8% | 0.475 | 3.33 s | 4.33 s | 39.8% |
| bm25+siglip2+rocchio+reranker | 39.2% | 57.4% | 66.6% | 0.473 | 3.29 s | 4.33 s | 40.0% |
| bm25+laion | 35.3% | 58.3% | 66.4% | 0.449 | 0.14 s | 0.23 s | 50.4% |
| laion+rocchio+reranker | 40.4% | 58.7% | 65.9% | 0.485 | 1.69 s | 2.12 s | 38.5% |
| clip+reranker | 39.6% | 59.3% | 65.8% | 0.475 | 1.66 s | 2.21 s | 38.1% |
| bm25+reranker | 39.1% | 56.2% | 64.2% | 0.466 | 1.77 s | 2.48 s | 37.9% |
| bm25+laion+rocchio | 34.0% | 56.7% | 64.2% | 0.434 | 0.15 s | 0.23 s | 47.2% |
| bm25+clip | 33.0% | 54.9% | 64.1% | 0.421 | 0.14 s | 0.23 s | 47.1% |
| clip+rocchio+reranker | 37.2% | 54.9% | 61.3% | 0.446 | 1.70 s | 2.24 s | 36.2% |
| bm25+clip+rocchio | 30.1% | 51.0% | 60.8% | 0.393 | 0.15 s | 0.22 s | 43.5% |
| laion | 26.9% | 49.7% | 59.1% | 0.366 | 0.03 s | 0.03 s | 59.1% |
| laion+rocchio | 21.3% | 43.0% | 55.7% | 0.309 | 0.03 s | 0.04 s | 55.7% |
| bm25 | 26.0% | 43.9% | 50.8% | 0.334 | 0.10 s | 0.18 s | 31.1% |
| clip | 21.7% | 39.9% | 49.1% | 0.296 | 0.03 s | 0.03 s | 49.1% |
| clip+rocchio | 16.2% | 33.6% | 45.6% | 0.240 | 0.03 s | 0.04 s | 45.6% |
| course | 21.6% | 36.0% | 44.7% | 0.281 | 1.61 s | 2.17 s | 27.7% |

## Effect of each component on Recall@10

| Added component | Pairs | Better in | Mean change | Range |
| --- | --- | --- | --- | --- |
| bm25 | 12 | 8 | +4.0 points | -3.5 to +15.2 |
| laion instead of clip | 8 | 8 | +4.3 points | +0.6 to +10.1 |
| reranker | 13 | 10 | +5.6 points | -3.7 to +16.7 |
| rocchio | 12 | 0 | -2.2 points | -4.5 to +0.0 |
| siglip2 instead of clip | 8 | 7 | +9.2 points | -0.2 to +22.3 |

## Finding a photo from an altered copy

| System | R@1 | R@10 |
| --- | --- | --- |
| laion | 100.0% | 100.0% |
| laion+rocchio | 99.5% | 100.0% |
| siglip2 | 99.5% | 100.0% |
| siglip2+rocchio | 99.5% | 100.0% |
| clip | 98.5% | 100.0% |
| clip+rocchio | 95.5% | 99.5% |
| course | 92.5% | 95.5% |

## Test queries

siglip2 against course: +27.1 points Recall@10, 95% interval +23.6 to +30.6.

| System | R@1 | R@5 | R@10 | MRR@10 | p50 | p95 |
| --- | --- | --- | --- | --- | --- | --- |
| **siglip2** | 43.6% | 65.8% | 74.8% | 0.536 | 0.09 s | 0.09 s |
| course | 22.6% | 39.3% | 47.7% | 0.299 | 1.73 s | 2.54 s |
