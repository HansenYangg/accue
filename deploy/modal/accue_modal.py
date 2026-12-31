"""accue analysis server on Modal (serverless; free monthly credits cover normal use).

Deploy (from the repo root, after pushing to GitHub):
    ACCUE_REF=$(git rev-parse HEAD) modal deploy deploy/modal/accue_modal.py

The image installs the API straight from GitHub at ACCUE_REF, so each deploy picks up exactly
that commit. The website (Vercel) calls the printed *.modal.run URL via VITE_API_URL.
"""

import os

import modal

REF = os.environ.get("ACCUE_REF", "master")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "libgl1", "libglib2.0-0")
    .pip_install(
        f"accue-api @ git+https://github.com/HansenYangg/accue.git@{REF}#subdirectory=services/api",
        extra_index_url="https://archive.panda3d.org/",
    )
    .env({
        "ACCUE_WORKERS": "2",
        "NUMBA_CACHE_DIR": "/tmp/numba",
        "ACCUE_CORS": "https://accue.vercel.app,http://localhost:5173",
        "ACCUE_CORS_REGEX": "https://accue[a-z0-9-]*[.]vercel[.]app",  # no backslashes: Modal's env layer rejects them
    })
)

app = modal.App("accue", image=image)


@app.function(cpu=2.0, memory=2048, timeout=300, scaledown_window=300)
@modal.concurrent(max_inputs=4)
@modal.asgi_app()
def api():
    from accue.api.main import app as fastapi_app

    return fastapi_app
