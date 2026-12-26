FROM python:3.11-slim

# Replicas run on the CPU, and these wheels leave out gigabytes of CUDA libraries.
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*

COPY requirements.txt constraints.txt ./
RUN pip install --no-cache-dir torch==2.4.1 -c constraints.txt --index-url ${TORCH_INDEX} --extra-index-url https://pypi.org/simple && \
    pip install --no-cache-dir -r requirements.txt -c constraints.txt && \
    python -m nltk.downloader -d /usr/local/share/nltk_data stopwords

COPY app/ ./app/
COPY scripts/ ./scripts/

EXPOSE 8000

# Only nginx can reach this port, and it sets the address of the visitor itself.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers", "--forwarded-allow-ips", "*"]
