# Paste this one file into a Hugging Face Space (SDK: Docker). It pulls accue from GitHub and builds
# the whole app (website + analysis server) as one. To ship new code: push to GitHub, then in the
# Space open Settings -> "Factory rebuild".
FROM node:22-slim AS src
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates && rm -rf /var/lib/apt/lists/*
RUN git clone --depth 1 https://github.com/HansenYangg/accue.git /src

# --- 1. build the website ---
FROM node:22-slim AS web
WORKDIR /web
COPY --from=src /src/apps/web ./
RUN npm ci && npm run build

# --- 2. the server ---
FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 libx11-6 libxext6 libxrender1 libsm6 \
    && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    NUMBA_CACHE_DIR=/tmp/numba \
    ACCUE_WORKERS=2 \
    ACCUE_STATIC=/home/user/app/static
WORKDIR /home/user/app
COPY --chown=user --from=src /src/services/api/pyproject.toml ./
COPY --chown=user --from=src /src/services/api/accue ./accue
RUN pip install --no-cache-dir --user . --extra-index-url https://archive.panda3d.org/
COPY --chown=user --from=web /web/dist ./static

EXPOSE 7860
CMD ["sh", "-c", "uvicorn accue.api.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
