PYTHON = python3.11
PIP    = pip

.PHONY: install run test lint build-index stack help

help:
	@echo "Available commands:"
	@echo "  make install      Install all dependencies"
	@echo "  make run          Start the dev server (hot-reload)"
	@echo "  make test         Run test suite"
	@echo "  make lint         Check code style with ruff"
	@echo "  make build-index  Encode the photos and build the FAISS index"
	@echo "  make stack        Start the scaled version in Docker on port 8001"

install:
	$(PYTHON) -m venv env
	. env/bin/activate && $(PIP) install -r requirements-dev.txt -c constraints.txt
	. env/bin/activate && playwright install --only-shell chromium

run:
	uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

test:
	pytest -v

lint:
	ruff check app/ evaluation/ scripts/ tests/

build-index:
	$(PYTHON) -m scripts.build_index

stack:
	docker compose up -d --build
