import os
import warnings

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("CUDA_MODULE_LOADING", "LAZY")

# PyTorch 2.6+ defaults weights_only=True; CLIP/open_clip need weights_only=False. Patch before any torch use.
import torch
_orig_torch_load = torch.serialization.load
def _patched_torch_load(*args, **kwargs):
    kwargs["weights_only"] = False  # force: override PyTorch 2.6 default and any caller passing True
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*TorchScript archive.*", category=UserWarning)
        return _orig_torch_load(*args, **kwargs)
_patched_torch_load._cybersight_patched = True  # so fundus_validator skips re-patching
torch.serialization.load = _patched_torch_load
torch.load = _patched_torch_load

from contextlib import asynccontextmanager
from datetime import datetime

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError

from api.routes import router
from api.auth_routes import router as auth_router
from api.admin_routes import router as admin_router
from config import settings
from utils.rate_limit import RateLimitMiddleware
from utils.app_logger import (
    log_startup,
    log_models_loading,
    log_models_ready,
    log_ready,
    log_shutdown,
)
from services import service_manager


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan: on startup, preload models and log readiness;
    on shutdown, log clean stop.
    """
    # --- Startup ---
    print()
    log_startup(settings.API_VERSION, settings.DEVICE, settings.DEBUG)
    log_models_loading()
    try:
        service_manager.preload_models()
        if settings.USE_MODEL_API:
            log_models_ready(f"Model API at {settings.MODEL_SERVICE_URL}")
        else:
            log_models_ready(None)
    except Exception:
        if settings.USE_MODEL_API:
            log_models_ready(f"Model API at {settings.MODEL_SERVICE_URL}")
    log_ready(settings.HOST, settings.PORT)
    print()
    yield
    # --- Shutdown ---
    print()
    log_shutdown()
    print()


_api_description = (
    settings.API_DESCRIPTION
    + " This system is an assistive tool only and is not a substitute for professional medical diagnosis or treatment."
)
if settings.USE_MODEL_API:
    _api_description += (
        f"\n\n**Model as separate service:** Prediction and model-info responses are returned from the **Model API** at `{settings.MODEL_SERVICE_URL}`. "
        "This gateway forwards your image (or request) to that service and returns its response."
    )

app = FastAPI(
    title=settings.API_TITLE,
    description=_api_description,
    version=settings.API_VERSION,
    docs_url="/api/documentation",
    redoc_url="/api/documentation/redoc",
    openapi_url="/openapi.json",
    lifespan=lifespan,
)

# Rate limiting first (per IP, requests per minute)
if settings.RATE_LIMIT_ENABLED and settings.MAX_REQUESTS_PER_MINUTE > 0:
    app.add_middleware(RateLimitMiddleware, max_requests_per_minute=settings.MAX_REQUESTS_PER_MINUTE)

# CORS: allow frontend (e.g. doctor dashboard) to call this API from another origin
_cors = dict(
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
if settings.CORS_ALLOW_HF_SPACE:
    _cors["allow_origin_regex"] = r"https://[a-zA-Z0-9_.-]+\.hf\.space"
app.add_middleware(CORSMiddleware, **_cors)


# --- Global error handlers (validation and unhandled exceptions) ---

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content={
            "error": "Validation Error",
            "detail": "Invalid request data",
            "timestamp": datetime.utcnow().isoformat(),
            "validation_errors": exc.errors(),
        },
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal Server Error",
            "detail": "An unexpected error occurred",
            "timestamp": datetime.utcnow().isoformat(),
        },
    )


# All API endpoints live under /api/v1
app.include_router(router, prefix="/api/v1")
app.include_router(auth_router, prefix="/api/v1")
app.include_router(admin_router, prefix="/api/v1")


@app.get("/", tags=["Root"])
async def root():
    """Root URL: welcome message, version, link to docs and health."""
    return {
        "message": "Welcome to CyberSight Medical AI API",
        "version": settings.API_VERSION,
        "documentation": "/api/documentation",
        "health": "/api/v1/",
        "available_models": service_manager.get_available_models(),
    }


if __name__ == "__main__":
    import sys
    from pathlib import Path
    import uvicorn

    # Ensure project root is on path so "from config import ..." works
    sys.path.insert(0, str(Path(__file__).parent.resolve()))
    # Use import string when reload=True so uvicorn can restart the app on code change
    app_ref = "main:app" if settings.DEBUG else app
    uvicorn.run(
        app_ref,
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG,
        log_level=settings.LOG_LEVEL.lower(),
    )
