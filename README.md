# tebei: Text-Image Search Engine

> Search 31,783 photos by describing them in English or Indonesian, or with another photo.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green)
![SigLIP 2](https://img.shields.io/badge/SigLIP_2-base-purple)
![FAISS](https://img.shields.io/badge/FAISS-IndexFlatIP-orange)

tebei was built by three students for the Information Retrieval course at
Universitas Indonesia (2025/2026). The course version combined CLIP, BM25,
Rocchio feedback, and a cross-encoder reranker. This version comes from measuring
those components: most of them did not earn their cost, so they were removed.

## Results

Each query describes one photo, and the system must find that photo among all
31,783. These 1,000 test queries were not used to choose the system.

| System | Recall@1 | Recall@10 | p95 search time (CPU) |
|---|---|---|---|
| Course version | 22.6% | 47.7% | 2.54 s |
| **This version** | **43.6%** | **74.8%** | **0.09 s** |

Recall@10 rose by 27.1 points (95% interval 23.6 to 30.6).

The components were chosen on 1,000 other queries by comparing all 26 possible
combinations with a rule that was fixed before the comparison:

| Component | Decision | Reason |
|---|---|---|
| SigLIP 2 | Kept | Alone it ties the best Recall@10, 71.0% |
| BM25 | Removed | Adds 0.0 points to SigLIP 2 |
| Rocchio feedback | Removed | Never raised Recall@10 in 12 comparisons |
| Reranker | Removed | More than 1 second per search |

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
    encoder --> index[(FAISS index)]
    index --> results[Most similar photos]
```

1. A query counts as English if at least 60% of its words are common in the photo
   captions. This rule is right for all 2,000 English and 1,000 Indonesian
   evaluation queries.
2. `opus-mt-id-en` translates the other queries.
3. SigLIP 2 turns the text or photo into a vector.
4. FAISS compares it with the vector of every photo and returns the closest ones.

## Tech Stack

| Layer | Technology |
|---|---|
| Web | FastAPI, Uvicorn, slowapi rate limits, plain JavaScript |
| Image model | [SigLIP 2 base](https://huggingface.co/google/siglip2-base-patch16-224) with Hugging Face Transformers |
| Translation | [opus-mt-id-en](https://huggingface.co/Helsinki-NLP/opus-mt-id-en) |
| Vector search | FAISS `IndexFlatIP` |
| Data | [Flickr30k](https://www.kaggle.com/datasets/srinivasac/flickr30k-dataset) |

## Getting Started

### Prerequisites

- Python 3.11+ (for local dev) or Docker
- Flickr30k dataset ([Kaggle](https://www.kaggle.com/datasets/srinivasac/flickr30k-dataset))
- Gemini API key from [Google AI Studio](https://aistudio.google.com/) *(optional)*

### Local Development

```bash
# 1. Clone and create virtual environment
git clone <repo-url>
cd tebei
python3 -m venv env
source env/bin/activate        # Windows: env\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt -c constraints.txt

# 3. Place the dataset
mkdir -p data/raw/Images
# Copy all .jpg images to data/raw/Images/
# Copy captions.txt to data/raw/captions.txt

# 4. Configure environment
cp .env.example .env
# GEMINI_API_KEY is optional

# 5. Build the FAISS index (runs once, slow without DEVICE=cuda)
python -m scripts.build_index

# 6. Start the development server (hot-reload)
make run
# → http://localhost:8000
```

### Docker (Production)

```bash
# 1. Place dataset files (same as step 3 above)

# 2. Create .env (GEMINI_API_KEY is optional)
cp .env.example .env

# 3. Build the index inside Docker
docker-compose run --rm app python -m scripts.build_index

# 4. Build and start the service
docker-compose build
docker-compose up -d

# → http://localhost:8001
```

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
    image_index.py         FAISS index and the model it was built with
    caption_store.py       captions shown with the photos
    query_expansion.py     optional Gemini descriptions
    suggestions.py         popular terms and autocomplete
  static/, templates/      web page
scripts/build_index.py     embeds all photos and saves the index
evaluation/                query sets, metrics, scoring, and saved results
tests/                     tests with a small dataset and stand-in models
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

Health check endpoint for uptime monitoring.

**Response:** `{ "status": "ok" }`

---

### `GET /docs`

Auto-generated Swagger UI (provided by FastAPI). Available at `/docs`.

---

## Development

### Running Tests

```bash
make test
```

The tests use a small temporary dataset and stand-in models, so they need neither
Flickr30k nor model downloads. They check behavior, not search quality.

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
```

---

## Design Decisions

**One model instead of a pipeline.** SigLIP 2 alone scored as well as every larger
combination that was fast enough. It also ignores captions, so photos without any
are found equally well.

**Exact search.** With about 31,000 vectors, comparing all of them is fast enough,
so an approximate index would only add errors. The index records the model it was
built with, and the app refuses an index of another model.

**Local translation.** The course version read Google Translate's web page, which
refused all 100 requests in the evaluation. The local model needs no key and cannot
be blocked.

## Known Limitations

- Translation only covers Indonesian. Other languages are treated as Indonesian.
- Very short Indonesian queries can be translated oddly. Words that also exist in
  English captions, such as "air" (water), are not translated.
- The caption of an uploaded photo is shown but does not affect the search.
- The Indonesian evaluation queries are translated captions, not queries that
  people typed.
- Behavior with many simultaneous users has not been measured.

## Team

| Name | NPM |
|---|---|
| Muhammad Hafiz | 2206082732 |
| Ratu Nadya Anjania | 2206029752 |
| Wahyu Hidayat | 2206081894 |

---

*Built for the Information Retrieval course, Faculty of Computer Science, Universitas Indonesia  2025/2026.*
