"""FastAPI app. Run: uvicorn accue.api.main:app --port 8000"""

from __future__ import annotations

import logging
import os
import json
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from accue.engine.planner import plan
from accue.engine.search import shutdown_pool, warm_pool
from accue.schemas import ShotRequest, ShotResponse
from accue.vision.errors import VisionError
from accue.vision.pipeline import MAX_FILE_BYTES, MAX_IMAGES, ReconstructResponse, reconstruct

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


@asynccontextmanager
async def lifespan(_: FastAPI):
    warm_pool()  # numba JIT + one warm process per worker, ~5 s
    yield
    shutdown_pool()


app = FastAPI(title="accue", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in os.environ.get("ACCUE_CORS", "http://localhost:5173,http://127.0.0.1:5173").split(",")],
    # e.g. ACCUE_CORS_REGEX=https://accue(-[a-z0-9-]+)?\.vercel\.app to also allow Vercel preview deploys
    allow_origin_regex=os.environ.get("ACCUE_CORS_REGEX") or None,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


def _error(status: int, code: str, message: str, **extra) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message, **extra}})


@app.exception_handler(RequestValidationError)
async def _validation(_: Request, exc: RequestValidationError):
    first = exc.errors()[0] if exc.errors() else {}
    msg = str(first.get("msg", "Invalid request")).removeprefix("Value error, ")
    return _error(422, "invalid_layout", msg)


@app.exception_handler(VisionError)
async def _vision(_: Request, exc: VisionError):
    return _error(422, exc.code, exc.message, image_index=exc.image_index)


@app.exception_handler(Exception)
async def _unexpected(_: Request, exc: Exception):
    """Anything unforeseen: log it with the traceback, and give the user a clear, honest message
    instead of a bare 500."""
    logging.getLogger("accue").exception("unhandled error")
    if isinstance(exc, MemoryError):
        return _error(503, "busy", "The server is out of memory right now. Please try again in a moment.")
    return _error(500, "internal", "Something went wrong on our side while working this out. Please try again; "
                  "if it keeps happening, nudge a ball slightly and retry.")


@app.get("/api/health")
def health() -> dict:
    return {"ok": True}


@app.post("/api/shots", response_model=ShotResponse)
def shots(req: ShotRequest) -> ShotResponse:
    return plan(req)


@app.post("/api/reconstruct", response_model=ReconstructResponse)
async def reconstruct_endpoint(
    files: list[UploadFile] = File(...),
    corners: str | None = Form(default=None, description="JSON: per image, 4 [u,v] playing-surface corners or null"),
) -> ReconstructResponse:
    if not files:
        raise VisionError("no_images", "Upload at least one image.")
    if len(files) > MAX_IMAGES:
        raise VisionError("too_many_images", f"Upload at most {MAX_IMAGES} images of the same position.")
    blobs: list[bytes] = []
    for i, f in enumerate(files):
        data = await f.read(MAX_FILE_BYTES + 1)
        if len(data) > MAX_FILE_BYTES:
            raise VisionError("file_too_large", f"Image {i + 1} is larger than {MAX_FILE_BYTES // 2**20} MB.", i)
        blobs.append(data)
    # CPU-heavy: run off the event loop
    from starlette.concurrency import run_in_threadpool

    manual = None
    if corners:
        try:
            manual = json.loads(corners)
            assert isinstance(manual, list)
        except (ValueError, AssertionError) as e:
            raise VisionError("bad_corners", "Corner data couldn't be read.") from e
    return await run_in_threadpool(reconstruct, blobs, manual)


# Production: serve the built website from this same server (one app, one address, like local dev).
# Set ACCUE_STATIC to the Vite build folder (apps/web/dist); unset in dev, where Vite serves it.
_static = os.environ.get("ACCUE_STATIC")
if _static and os.path.isdir(_static):
    from fastapi.staticfiles import StaticFiles

    app.mount("/", StaticFiles(directory=_static, html=True), name="web")
