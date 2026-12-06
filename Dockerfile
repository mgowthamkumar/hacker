FROM python:3.12-slim

WORKDIR /app

ENV AUTOHIRE_DATA_DIR=/app/data \
    HF_HOME=/app/data/.cache/huggingface \
    SENTENCE_TRANSFORMERS_HOME=/app/data/.cache/huggingface \
    AUTOHIRE_CHROMA_DIR=/app/data/chroma_db \
    AUTOHIRE_PRELOAD_MODEL=true \
    HOST=0.0.0.0

# Install system deps
RUN apt-get update && apt-get install -y --no-install-recommends build-essential && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY . /app

RUN mkdir -p /app/data

EXPOSE 5501

# Use single worker to keep BGE Base model memory footprint bounded per container.
# Bind 0.0.0.0 by default inside the container so Railway/platform ingress can reach PORT.
CMD ["sh", "-c", "uvicorn backendreal:app --host ${HOST:-0.0.0.0} --port ${PORT:-5501} --workers 1"]
