FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    AUTOHIRE_DATA_DIR=/app/data \
    HF_HOME=/app/data/.cache/huggingface \
    SENTENCE_TRANSFORMERS_HOME=/app/data/.cache/huggingface \
    AUTOHIRE_CHROMA_DIR=/app/data/chroma_db \
    AUTOHIRE_PRELOAD_MODEL=false \
    AUTOHIRE_EMBED_BATCH_SIZE=8 \
    AUTOHIRE_ENABLE_SPACY=false \
    HOST=0.0.0.0

COPY requirements.txt /app/requirements.txt

# Install CPU-only PyTorch wheel first (avoids ~2 GB CUDA runtime bloat on Linux), then remaining deps
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch \
    && pip install --no-cache-dir -r /app/requirements.txt

# Non-root user for container security
RUN adduser --disabled-password --gecos "" appuser \
    && mkdir -p /app/data \
    && chown -R appuser:appuser /app

COPY --chown=appuser:appuser . /app

USER appuser

EXPOSE 5501

# Single worker bounds BGE Base memory footprint per container; binds $PORT on 0.0.0.0.
CMD ["sh", "-c", "uvicorn backendreal:app --host ${HOST:-0.0.0.0} --port ${PORT:-5501} --workers 1"]
