"""
Structured console output for the application.

Provides consistent, formal log lines for startup, readiness, and shutdown.
Used by the main application entry point for industrial/production-style terminal output.
"""
from datetime import datetime

# Log level tags for structured output
TAG_STARTUP = "STARTUP"
TAG_CONFIG = "CONFIG"
TAG_MODELS = "MODELS"
TAG_READY = "READY"
TAG_SHUTDOWN = "SHUTDOWN"


def _timestamp() -> str:
    """Return current UTC timestamp in ISO format for log lines."""
    return datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")


def log(tag: str, message: str) -> None:
    """
    Print a single structured log line to stdout.

    Format: [timestamp] [TAG] message
    """
    print(f"[{_timestamp()}] [{tag}] {message}")


def log_startup(version: str, device: str, debug: bool) -> None:
    """Log application startup header."""
    log(TAG_STARTUP, f"CyberSight Medical AI API v{version}")
    log(TAG_CONFIG, f"Device: {device} | Debug: {debug}")


def log_models_loading() -> None:
    """Log that models are being loaded."""
    log(TAG_MODELS, "Loading registered disease models...")


def log_models_ready(model_source: str | None = None) -> None:
    """Log that models are ready (model_source e.g. 'API at http://...' or None for local)."""
    if model_source:
        log(TAG_MODELS, f"Prediction source: {model_source}")
    else:
        log(TAG_MODELS, "Models loaded successfully.")


def log_ready(host: str, port: int) -> None:
    """Log that the API is ready to accept requests."""
    base = f"http://{host}:{port}" if host == "0.0.0.0" else f"http://localhost:{port}"
    log(TAG_READY, f"API available at {base}")
    log(TAG_READY, "API documentation: {}/api/documentation".format(base))


def log_shutdown() -> None:
    """Log application shutdown."""
    log(TAG_SHUTDOWN, "Application stopped.")
