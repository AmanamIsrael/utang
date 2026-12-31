FROM rust:1-slim-bookworm AS tinyasr-builder

ARG TINYASR_COMMIT=c2e03f26442ab2e4b9e14c3919a85eede2f86d84

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build
RUN git clone --filter=tree:0 --no-checkout --depth 1 https://github.com/dkaraush/tinyasr.git . \
    && git sparse-checkout init --cone \
    && git sparse-checkout set src include \
    && git fetch --depth 1 origin "${TINYASR_COMMIT}" \
    && git checkout "${TINYASR_COMMIT}" \
    && sed -i 's/crate-type = \["rlib", "staticlib"\]/crate-type = ["rlib", "staticlib", "cdylib"]/' Cargo.toml \
    && cargo build --release --features c-api

FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UTANG_ENGINE=onnx \
    UTANG_CACHE_DIR=/cache \
    UTANG_CPU_THREADS=4 \
    UTANG_TINYASR_LIB=/usr/local/lib/libtinyasr.so

RUN apt-get update && apt-get install -y --no-install-recommends \
    espeak-ng \
    libsndfile1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY --from=tinyasr-builder /build/target/release/libtinyasr.so /usr/local/lib/libtinyasr.so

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
