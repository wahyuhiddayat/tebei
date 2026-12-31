# tebei: Text-Image Search Engine

> Search 31,783 photos by describing them in English or Indonesian, or with another photo.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green)
![SigLIP 2](https://img.shields.io/badge/SigLIP_2-base-purple)
![FAISS](https://img.shields.io/badge/FAISS-IndexFlatIP-orange)
[![CI](https://github.com/wahyuhiddayat/tebei/actions/workflows/ci.yml/badge.svg)](https://github.com/wahyuhiddayat/tebei/actions/workflows/ci.yml)

tebei was built by three students for the Information Retrieval course at
Universitas Indonesia (2025/2026). It searches with one image model, SigLIP 2, which
was chosen by comparing 26 combinations of image models, BM25, Rocchio feedback, and a
cross-encoder reranker. The [slides](docs/tebei-slides.pdf) tell the whole story.

## Results

Each query describes one photo, and the system must find that photo among all
31,783. These 1,000 test queries were not used to choose the system.

| Recall@1 | Recall@10 | p95 search time (CPU) |
|---|---|---|
| 43.6% | 74.8% | 0.09 s |

### How the System Was Chosen

1. **Start with the usual techniques.** CLIP finds photos by their content, BM25
   matches words in captions, Rocchio feedback adjusts the query, and a reranker
   reorders the results. All four together reach 66.8% Recall@10 and take 4.33 s.
2. **Measure each one.** Three image models and the other techniques give 26 possible
   combinations. All were scored on the same 1,000 development queries.
3. **Pick by a fixed rule.** Among the systems that answer within 1 second and score
   within 2 points of the best, the one with the fewest components wins.

SigLIP 2 alone won, with 71.0% Recall@10 in 0.09 s:

| Component | Decision | Reason |
|---|---|---|
| SigLIP 2 | Used | Alone it ties the best Recall@10, 71.0% |
| BM25 | Not used | Adds 0.0 points to SigLIP 2 |
| Rocchio feedback | Not used | Never raised Recall@10 in 12 comparisons |
| Reranker | Not used | More than 1 second per search |

Only one photo counts as correct for each query, although others may fit too. The
scores therefore compare systems and do not state how often users are satisfied.
[docs/evaluation.md](docs/evaluation.md) has the method, limits, and full results.

**Indonesian queries** reach 61.4% Recall@10 on the development queries, against
71.0% for the same queries in English. Without translation they reach 52.0%.

## Features

| Feature | Description |
|---|---|
| **Text search** | Finds photos by their content, so photos do not need captions |
| **Photo search** | Finds photos that look like an uploaded photo |
| **Indonesian queries** | Translated to English by a local model, without an API key |
| **Autocomplete and suggestions** | Frequent caption words and word pairs in a Patricia tree |
| **Upload** | Adds a photo to the index, searchable immediately |
| **Query expansion** | Optional. Gemini writes three descriptions of a query, and their embeddings are averaged. Off without an API key, and its effect has not been measured |

## How It Works

```mermaid
flowchart LR
    text[Text query] --> language{English?}
    language -- yes --> encoder
    language -- no --> translation[Indonesian to English model] --> encoder
    photo[Photo query] --> encoder[SigLIP 2]
    encoder --> index[(Photo index)]
    index --> results[Most similar photos]
```

1. A query counts as English if at least 60% of its words are common in the photo
   captions. This rule is right for all 2,000 English and 1,000 Indonesian
   evaluation queries.
2. `opus-mt-id-en` translates the other queries.
3. SigLIP 2 turns the text or photo into a vector.
4. The photo index compares it with the vector of every photo and returns the
   closest ones. This is FAISS in the simple setup and Qdrant in the scaled one.

## Scaling

The same app runs in two setups. For development, one process keeps everything in
local files. For many users, `docker-compose.yml` starts several replicas of the app
that share all their data:

```mermaid
flowchart LR
    users[Users] --> nginx[nginx load balancer]
    nginx --> app1[app replica 1]
    nginx --> app2[app replica 2]
    nginx --> appn[app replica n]
    app1 & app2 & appn --> qdrant[(Qdrant: vectors and captions)]
    app1 & app2 & appn --> redis[(Redis: rate limits)]
    nginx --> files[(Photo files)]
```

| Problem with one process | Solution |
|---|---|
| Models handle one search at a time | Replicas search in parallel. nginx sends each request to the least busy one |
| Uploads are only known to the process that got them | Qdrant holds all photos, so every replica finds a new one at once |
| Each process counts requests on its own | Redis counts them for all replicas together |
| A crash stops the whole site | nginx repeats a failed search on another replica and drops replicas that are gone |
| Popular queries are computed again and again | Each replica caches the vectors of the last 4,096 queries |
| Photos occupy the app | nginx serves photos and static files itself |

Change the number of replicas with one variable:

```bash
APP_REPLICAS=4 docker compose up -d
```

**Measured** on a GitHub Actions machine with 4 virtual CPUs, one CPU thread per
replica, and 31,783 random vectors. Each user sends a new query as soon as the last
one is answered:

| Setup | Users | Searches/s | p50 | p95 | Errors |
|---|---|---|---|---|---|
| 1 replica | 1 | 5.8 | 0.13 s | 0.13 s | 0 |
| 1 replica | 10 | 8.7 | 1.15 s | 1.16 s | 0 |
| 1 replica | 50 | 8.7 | 5.09 s | 6.34 s | 0 |
| 3 replicas | 1 | 7.9 | 0.12 s | 0.13 s | 0 |
| 3 replicas | 10 | 17.7 | 0.55 s | 0.71 s | 0 |
| 3 replicas | 50 | 17.7 | 2.81 s | 3.02 s | 0 |
| 3 replicas, one killed during the test | 10 | 16.2 | 0.63 s | 0.71 s | 0 |

Three replicas answer twice as many searches as one, and losing one causes no failed
search. The gain is not threefold, probably because the replicas, Qdrant, nginx, and
the simulated users share four CPUs. These are single 15 to 20 second runs, so small
differences mean little. Every push repeats them in [ci.yml](.github/workflows/ci.yml),
and `python -m scripts.load_test` runs them against any setup with
`RATE_LIMIT_ENABLED=false`.

What it does not cover: all replicas share one folder of photo files, so the setup
runs on one machine. Several machines would need object storage for the photos and an
orchestrator such as Kubernetes. The project is not deployed publicly.

## Tech Stack

| Layer | Technology |
|---|---|
| Web | FastAPI, Uvicorn, slowapi rate limits, plain JavaScript |
| Image model | [SigLIP 2 base](https://huggingface.co/google/siglip2-base-patch16-224) with Hugging Face Transformers |
| Translation | [opus-mt-id-en](https://huggingface.co/Helsinki-NLP/opus-mt-id-en) |
| Vector search | FAISS `IndexFlatIP`, or Qdrant when scaled |
| Scaled setup | Docker Compose, nginx, Qdrant, Redis |
| Data | [Flickr30k](https://www.kaggle.com/datasets/srinivasac/flickr30k-dataset) |

## Getting Started

### Prerequisites

- Python 3.11. PyTorch 2.4.1 has no packages for 3.13 and later
- About 10 GB of disk space for the photos, models, and packages
- Docker, only for the scaled setup
- Flickr30k dataset ([Kaggle](https://www.kaggle.com/datasets/srinivasac/flickr30k-dataset))
- Gemini API key from [Google AI Studio](https://aistudio.google.com/) *(optional)*

### Local Development

```bash
# 1. Clone and create virtual environment
git clone https://github.com/wahyuhiddayat/tebei.git
cd tebei
python3.11 -m venv env
source env/bin/activate        # Windows: env\Scripts\activate

# 2. Install dependencies
pip install -r requirements-dev.txt -c constraints.txt
playwright install --only-shell chromium   # for the browser tests

# 3. Place the dataset
mkdir -p data/raw/Images
# Copy the 31,783 .jpg files of the Kaggle download to data/raw/Images/
# Copy its captions.txt to data/raw/captions.txt

# 4. Configure environment
cp .env.example .env
# GEMINI_API_KEY is optional

# 5. Build the FAISS index. This runs once and downloads SigLIP 2 (1.5 GB).
#    It is slow without a GPU, which DEVICE=cuda in .env selects.
python -m scripts.build_index

# 6. Start the development server (hot-reload)
make run
# → http://localhost:8000
```

### Docker (Scaled)

```bash
# 1. Build the index first, with steps 1 to 5 above

# 2. Start two app replicas, nginx, Qdrant, and Redis
docker compose up -d --build

# → http://localhost:8001
```

The first start downloads the models and copies the index to Qdrant. Each replica
used about 0.8 GB of memory in the load test.

### Environment Variables

| Variable | Default | Description |
|---|---|---|
| `APP_NAME` | `Text-Image Search Engine` | Application name |
| `IMAGES_DIR` | `data/raw/Images` | Directory with the photos |
| `CAPTIONS_FILE` | `data/raw/captions.txt` | Caption file |
| `INDEX_DIR` | `data/index/siglip2` | Directory of the photo index |
| `MAX_UPLOAD_SIZE` | `5242880` | Maximum upload size in bytes (5 MB) |
| `GEMINI_API_KEY` | *(empty)* | Gemini API key for LLM query expansion |
| `DEVICE` | `cpu` | Device for the models, `cpu` or `cuda` |
| `QDRANT_URL` | *(empty)* | Qdrant server. Empty uses the local index |
| `REDIS_URL` | *(empty)* | Redis server for rate limits. Empty counts in the process |
| `EXACT_SEARCH` | `true` | Compare with every photo in Qdrant. `false` uses its approximate index |
| `RATE_LIMIT_ENABLED` | `true` | Set to `false` only for load tests |

Docker Compose also reads `APP_REPLICAS` (default 2) and `THREADS_PER_REPLICA`
(default 2).

---

## Project Structure

```
app/
  main.py                  FastAPI app, loads the models at startup
  core/                    settings and rate limiter
  api/routes/              search and upload endpoints
  services/
    search_pipeline.py     translate, embed, and search
    translation.py         language check and Indonesian to English model
    image_encoder.py       SigLIP 2 embeddings of photos and texts
    photo_store.py         interface to the photos, and the version in local files
    qdrant_store.py        the version in Qdrant, shared by replicas
    image_index.py         FAISS index and the model it was built with
    caption_store.py       captions shown with the photos
    query_expansion.py     optional Gemini descriptions
    suggestions.py         popular terms and autocomplete
  static/, templates/      web page
scripts/
  build_index.py           embeds all photos and saves the index
  import_to_qdrant.py      copies the index and captions to Qdrant
  load_test.py             measures searches per second with many users
deploy/                    nginx configuration
evaluation/                query sets, metrics, scoring, and saved results
tests/
  unit/                    search pipeline, index, stores, translation, suggestions
  api/                     every endpoint, with the local store and with Qdrant
  frontend/                the web page in a real browser, on desktop and phone
  integration/             the running Docker setup with several replicas
.github/workflows/ci.yml   runs all of these on every push
```

## API Reference

All endpoints return JSON. The base URL is `http://localhost:8000`.

### `POST /api/search/text`

Search images using a natural language query.

**Request body** (`application/json`):
```json
{
  "query": "a dog running on the beach",
  "top_k": 12
}
```

**Response**:
```json
{
  "query": "a dog running on the beach",
  "total": 12,
  "results": [
    {
      "image_id": "3637013_4d4b3c7c2a.jpg",
      "score": 0.1482,
      "caption": "A brown dog runs across a sandy beach.",
      "image_url": "/images/3637013_4d4b3c7c2a.jpg"
    }
  ]
}
```

**Rate limit:** 15 requests / minute per IP

---

### `POST /api/search/image`

Search for visually similar images by uploading a query image.

**Request body** (`multipart/form-data`):
| Field | Type | Description |
|---|---|---|
| `image` | file | Query image (JPG, PNG, WEBP, JPE, JFIF) |
| `top_k` | int | Number of results, 1 to 100 (default: 12) |

**Response:** same schema as `/api/search/text`

**Rate limit:** 10 requests / minute per IP

---

### `GET /api/search/suggestions`

Returns a curated list of popular search terms derived from caption frequency.

**Response**:
```json
{ "suggestions": ["dog", "woman", "playing", "field", "bicycle"] }
```

---

### `GET /api/search/autocomplete?q={prefix}`

Returns autocomplete completions for the given prefix using the Patricia tree.

**Query params:** `q` — prefix string (minimum 1 character)

**Response**:
```json
{ "results": ["running", "runner", "runs"] }
```

---

### `POST /api/upload/image`

Upload a new image with a caption. The photo is searchable by its content immediately. A blank caption or an unreadable image returns 400.

**Request body** (`multipart/form-data`):
| Field | Type | Description |
|---|---|---|
| `image` | file | Image to upload (JPG, PNG, WEBP, JPE, JFIF; max 5 MB) |
| `caption` | string | Text description of the image |

**Response**:
```json
{
  "image_id": "a1b2c3d4...jpg",
  "image_url": "/images/a1b2c3d4...jpg",
  "caption": "A cat sitting on a windowsill."
}
```

**Rate limit:** 30 requests / minute per IP

---

### `GET /api/health`

Answers as long as the process runs.

**Response:** `{ "status": "ok" }`

---

### `GET /api/ready`

Answers once searches work. Returns 503 while the photo store is empty or cannot be
reached, so that no traffic is sent to that replica at startup.

**Response:** `{ "status": "ready" }`

---

### `GET /docs`

Auto-generated Swagger UI (provided by FastAPI). Available at `/docs`.

---

## Development

### Running Tests

```bash
make test
```

These tests use a small temporary dataset and stand-in models, so they need neither
Flickr30k nor model downloads. They check behavior, not search quality.

| Folder | Example of what is checked |
|---|---|
| `tests/unit` | Qdrant ranks photos in the same order as the local index |
| `tests/api` | A broken upload is refused and leaves no file behind |
| `tests/frontend` | A user uploads a photo and then finds it |
| `tests/integration` | Every replica finds a new photo, and all share one rate limit |

The integration tests are skipped unless a running Docker setup is given. They add a
photo to it, so use the random dataset that they come with, as
[ci.yml](.github/workflows/ci.yml) does:

```bash
python -m tests.integration.make_dataset   # refuses to run if data/raw has captions
docker compose up -d --build
TEBEI_STACK_URL=http://localhost:8001 pytest tests/integration --noconftest
```

### Reproducing the Results

With the dataset and index in place, this scores the app on the 1,000 development
queries and compares the rank of every query with the saved result:

```bash
python -m evaluation.score_search --baseline evaluation/results/59681c23/text/siglip2.json
```

It should report about 71.0% Recall@10. Use `--split test` for the 1,000 test queries
and `--indonesian` for the Indonesian ones. The comparison of all 26 systems needs
the other components, which are in commit `5194071`.
[docs/evaluation.md](docs/evaluation.md) explains both.

### Linting

The project uses [ruff](https://docs.astral.sh/ruff/) for fast Python linting.

```bash
make lint
# or
ruff check app/ evaluation/ scripts/ tests/
```

### Makefile Commands

```bash
make install      # Create venv and install dependencies
make run          # Start dev server with hot-reload on :8000
make test         # Run pytest
make lint         # Run ruff linter
make build-index  # Encode the photos and build the FAISS index
make stack        # Start the scaled setup in Docker on :8001
```

---

## Design Decisions

**One model instead of a pipeline.** SigLIP 2 alone scored as well as every larger
combination that was fast enough. It also ignores captions, so photos without any
are found equally well.

**Exact search.** With about 31,000 vectors, comparing all of them is fast enough,
so an approximate index would only add errors. The index records the model it was
built with, and the app refuses an index of another model.

**Local translation.** The local model needs no key and cannot be blocked. Google
Translate's web page refused all 100 requests in the evaluation.

**Qdrant instead of Elasticsearch.** The search only compares vectors, so a vector
database is enough. Its exact mode returns the same photos as the evaluated index.
For millions of photos, `EXACT_SEARCH=false` switches to its approximate index.

## Known Limitations

- Translation only covers Indonesian. Other languages are treated as Indonesian.
- Very short Indonesian queries can be translated oddly. Words that also exist in
  English captions, such as "air" (water), are not translated.
- The caption of an uploaded photo is shown but does not affect the search.
- The Indonesian evaluation queries are translated captions, not queries that
  people typed.
- The scaled setup shares a folder of photos, so it runs on one machine.
- Replicas read autocomplete words at startup, so they miss the words of new uploads.

## Team

| Name | NPM |
|---|---|
| Muhammad Hafiz | 2206082732 |
| Ratu Nadya Anjania | 2206029752 |
| Wahyu Hidayat | 2206081894 |

---

*Built for the Information Retrieval course, Faculty of Computer Science, Universitas Indonesia  2025/2026.*
