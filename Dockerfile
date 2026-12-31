# accue as one app: the Python server answers /api/* and serves the built website for everything else.
# Build from the repo root:  docker build -t accue . && docker run -p 7860:7860 accue  ->  http://localhost:7860
# (deploy/huggingface/Dockerfile is the same recipe, but pulls the code from GitHub.)

# --- 1. build the website ---
FROM node:22-slim AS web
WORKDIR /web
COPY apps/web/package.json apps/web/package-lock.json ./
RUN npm ci
COPY apps/web ./
RUN npm run build

# --- 2. the server ---
FROM python:3.11-slim
# shared libs panda3d (via pooltool) and OpenCV expect on a bare Debian image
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
COPY --chown=user services/api/pyproject.toml ./
COPY --chown=user services/api/accue ./accue
# pooltool pins a panda3d build that only lives on panda3d's own index
RUN pip install --no-cache-dir --user . --extra-index-url https://archive.panda3d.org/
COPY --chown=user --from=web /web/dist ./static

EXPOSE 7860
CMD ["sh", "-c", "uvicorn accue.api.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
