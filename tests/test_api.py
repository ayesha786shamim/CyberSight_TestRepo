"""
API tests for CyberSight backend. Run with: pytest tests/ -v
"""
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parent.parent
_DR_WEIGHTS = _ROOT / "models" / "DiabeticRetinopahyTrainedModel.pth"
_predict_skip = not _DR_WEIGHTS.is_file()
_predict_reason = "Trained weights missing (e.g. CI or clone without .pth)."


def test_health_check(client):
    """GET /api/v1/ returns healthy and lists models."""
    response = client.get("/api/v1/")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "version" in data
    assert "available_models" in data
    assert "diabetic_retinopathy" in data["available_models"]


def test_list_models(client):
    """GET /api/v1/models returns list and count."""
    response = client.get("/api/v1/models")
    assert response.status_code == 200
    data = response.json()
    assert "models" in data
    assert "count" in data
    assert data["count"] == len(data["models"])
    assert "diabetic_retinopathy" in data["models"]


def test_model_info(client):
    """GET /api/v1/models/diabetic_retinopathy returns model details."""
    response = client.get("/api/v1/models/diabetic_retinopathy")
    assert response.status_code == 200
    data = response.json()
    assert data["disease_type"] == "diabetic_retinopathy"
    assert data["num_classes"] == 5
    assert "class_names" in data
    assert data["image_size"] == 224


def test_model_info_unknown(client):
    """GET /api/v1/models/unknown_disease returns 404."""
    response = client.get("/api/v1/models/unknown_disease")
    assert response.status_code == 404


@pytest.mark.skipif(_predict_skip, reason=_predict_reason)
def test_predict_diabetic_retinopathy(client, sample_image_bytes, monkeypatch):
    """POST /api/v1/predict/diabetic_retinopathy with image returns prediction and disclaimer."""
    monkeypatch.setattr("api.routes.is_retinal_fundus", lambda _b: (True, None))
    files = {"file": ("test.png", sample_image_bytes, "image/png")}
    response = client.post("/api/v1/predict/diabetic_retinopathy", files=files)
    assert response.status_code == 200
    data = response.json()
    assert data["disease_type"] == "diabetic_retinopathy"
    assert "prediction" in data
    assert "class_name" in data["prediction"]
    assert "confidence" in data["prediction"]
    assert "probabilities" in data
    assert "interpretation" in data
    assert "metadata" in data
    assert "disclaimer" in data
    assert len(data["disclaimer"]) > 0
    # Explanation may be heatmap or placeholder
    assert "explanation_image_base64" in data
    assert "explanation_summary" in data


def test_predict_rejects_invalid_file_type(client):
    """POST with non-image type is rejected (400)."""
    files = {"file": ("bad.txt", b"not an image", "text/plain")}
    response = client.post("/api/v1/predict/diabetic_retinopathy", files=files)
    assert response.status_code == 400


def test_root(client):
    """GET / returns welcome and links."""
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert "message" in data
    assert "version" in data
    assert "documentation" in data
