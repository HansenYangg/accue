"""accue analysis server on Modal (serverless; free monthly credits cover normal use).

Deploy (from the repo root, after pushing to GitHub):
    ACCUE_REF=$(git rev-parse HEAD) modal deploy deploy/modal/accue_modal.py

The image installs the API straight from GitHub at ACCUE_REF, so each deploy picks up exactly
that commit. The website (Vercel) calls the printed *.modal.run URL via VITE_API_URL.
"""

import os

import modal

REF = os.environ.get("ACCUE_REF", "master")
CPUS = 8  # ~ a desktop's worth of shot-search workers


def _precompile() -> None:
    """Compile the physics (numba) once at build time and keep the cache in the image,
    so a fresh server starts in seconds instead of compiling for a minute."""
    from accue.physics.sim import warmup

    warmup()


image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "libgl1", "libglib2.0-0")
    .pip_install(
        f"accue-api @ git+https://github.com/HansenYangg/accue.git@{REF}#subdirectory=services/api",
        extra_index_url="https://archive.panda3d.org/",
    )
    .env({
        "ACCUE_WORKERS": str(CPUS),
        "NUMBA_CACHE_DIR": "/opt/numba-cache",
        # portable across Modal's host CPUs, so the build-time cache is reused at runtime
        "NUMBA_CPU_NAME": "x86-64-v3",
        "NUMBA_CPU_FEATURES": "+64bit,+avx,+avx2,+bmi,+bmi2,+cmov,+cx16,+cx8,+f16c,+fma,+fxsr,+lzcnt,"
                              "+mmx,+movbe,+popcnt,+sse,+sse2,+sse3,+sse4.1,+sse4.2,+ssse3,+xsave",
        "ACCUE_CORS": "https://accue.app,https://www.accue.app,https://accue.vercel.app,http://localhost:5173",
        "ACCUE_CORS_REGEX": "https://accue[a-z0-9-]*[.]vercel[.]app",  # no backslashes: Modal rejects them
    })
    .run_function(_precompile)
)

app = modal.App("accue", image=image)


@app.function(cpu=float(CPUS), memory=6144, timeout=300, scaledown_window=240)
@modal.concurrent(max_inputs=4)
@modal.asgi_app()
def api():
    from accue.api.main import app as fastapi_app

    return fastapi_app
