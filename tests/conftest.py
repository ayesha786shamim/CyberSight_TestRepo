"""
Pytest configuration and fixtures for API tests.
"""
import os
import sys
from pathlib import Path

# Project root on path so imports work
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

# CPU only for tests
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
from fastapi.testclient import TestClient

from main import app


@pytest.fixture
def client():
    """FastAPI test client; use this to call endpoints without running a server."""
    return TestClient(app)


@pytest.fixture
def sample_image_bytes():
    """Minimal valid PNG (224x224) for prediction tests."""
    from PIL import Image
    import io
    img = Image.new("RGB", (224, 224), color=(100, 120, 140))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()
