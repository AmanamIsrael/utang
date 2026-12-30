FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UTANG_ENGINE=onnx \
    UTANG_CACHE_DIR=/cache \
    UTANG_CPU_THREADS=4

RUN apt-get update && apt-get install -y --no-install-recommends \
    espeak-ng \
    libsndfile1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src

RUN pip install --no-cache-dir ".[cpu]" \
    && mkdir -p /cache /work

ENV HF_HUB_DISABLE_XET=1

WORKDIR /work
VOLUME ["/cache", "/work"]

ENTRYPOINT ["utang"]
CMD ["--help"]
