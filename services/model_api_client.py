"""
Model API client: send image to a separate model service via HTTP and return PredictionResult.

When USE_MODEL_API is True, the main API delegates prediction to this client instead of
running the model locally. The model service must expose the same contract:
  POST /api/v1/predict/{disease_type} with multipart file + include_explanation
  Response: JSON matching PredictionResponse (prediction, probabilities, interpretation, etc.)
"""
import httpx
from typing import Optional

from .prediction_service import PredictionResult
from config import settings


# API path that mirrors main app (so the model service can use the same routes)
PREDICT_PATH = "/api/v1/predict"
MODELS_PATH = "/api/v1/models"


def _response_to_prediction_result(data: dict) -> PredictionResult:
    """Build PredictionResult from model service JSON response."""
    pred = data["prediction"]
    meta = data["metadata"]
    return PredictionResult(
        disease_type=data["disease_type"],
        predicted_class=pred["class_id"],
        predicted_label=pred["class_name"],
        confidence=pred["confidence"],
        all_probabilities=data["probabilities"],
        severity_level=pred["severity"],
        interpretation=data["interpretation"],
        timestamp=meta["timestamp"],
        processing_time_ms=meta["processing_time_ms"],
        explanation_image_base64=data.get("explanation_image_base64"),
        explanation_summary=data.get("explanation_summary"),
    )


class ModelApiClient:
    """
    Client for the external model service. Sends image bytes via POST and returns
    a PredictionResult built from the JSON response.
    """

    def __init__(
        self,
        base_url: Optional[str] = None,
        timeout: Optional[int] = None,
    ):
        self.base_url = (base_url or settings.MODEL_SERVICE_URL).rstrip("/")
        self.timeout = timeout if timeout is not None else settings.MODEL_SERVICE_TIMEOUT

    async def predict(
        self,
        disease_type: str,
        image_bytes: bytes,
        filename: str = "image.jpg",
        include_explanation: bool = True,
    ) -> PredictionResult:
        """
        Send image to model service and return prediction.

        Args:
            disease_type: e.g. diabetic_retinopathy
            image_bytes: raw image file bytes
            filename: name for the multipart file (e.g. image.jpg)
            include_explanation: whether to request XAI heatmap from model service

        Returns:
            PredictionResult built from API response

        Raises:
            httpx.HTTPStatusError: on 4xx/5xx from model service
            httpx.RequestError: on connection/timeout errors
        """
        url = f"{self.base_url}{PREDICT_PATH}/{disease_type}"
        params = {"include_explanation": str(include_explanation).lower()}
        files = {"file": (filename, image_bytes)}

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(url, params=params, files=files)
            response.raise_for_status()
            data = response.json()

        return _response_to_prediction_result(data)

    async def get_model_info(self, disease_type: str) -> dict:
        """
        GET model info from the model service (e.g. class_names, image_size).
        Used when USE_MODEL_API is True so GET /models/{disease_type} still works.
        """
        url = f"{self.base_url}{MODELS_PATH}/{disease_type}"
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.get(url)
            response.raise_for_status()
            return response.json()
