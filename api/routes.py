"""
API routes for CyberSight. Prediction endpoints accept only JPG, JPEG, PNG
(validated by extension and MIME type). Optional Explainable AI (heatmap)
when include_explanation=true.
"""
from datetime import datetime

import httpx
from fastapi import APIRouter, UploadFile, File, HTTPException, status, Query

from .schemas import (
    HealthCheckResponse,
    ModelInfoResponse,
    AvailableModelsResponse,
    PredictionResponse,
)
from services import service_manager
from utils import ImageValidator, is_retinal_fundus
from config import settings

router = APIRouter()


# --- Health & discovery ---

@router.get(
    "/",
    response_model=HealthCheckResponse,
    summary="Health Check",
    description="Check if the API is running and list available disease models",
)
async def health_check():
    """Returns API status, version, and list of models (e.g. diabetic_retinopathy)."""
    return HealthCheckResponse(
        status="healthy",
        timestamp=datetime.now().isoformat(),
        version=settings.API_VERSION,
        available_models=service_manager.get_available_models(),
    )


@router.get(
    "/models",
    response_model=AvailableModelsResponse,
    summary="List Available Models",
    description="All disease types that support prediction",
)
async def list_models():
    return AvailableModelsResponse(
        models=service_manager.get_available_models(),
        count=len(service_manager.get_available_models()),
    )


_model_info_desc = (
    "Details for one model: classes, image size, device. "
    f"When using the separate Model API (USE_MODEL_API=true), this data is fetched from the model service at `{settings.MODEL_SERVICE_URL}`."
    if settings.USE_MODEL_API
    else "Details for one model: classes, image size, device."
)

@router.get(
    "/models/{disease_type}",
    response_model=ModelInfoResponse,
    summary="Get Model Information",
    description=_model_info_desc,
)
async def get_model_info(disease_type: str):
    try:
        service = service_manager.get_service(disease_type)
        info = await service.get_model_info_async()
        return ModelInfoResponse(**info)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Model not found: {disease_type}",
        )
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error retrieving model information",
        )


# --- Prediction (only JPG, JPEG, PNG; optional Explainable AI) ---

_predict_desc = (
    "Upload a medical image (JPG, JPEG or PNG only). Returns prediction and optional explanation heatmap. "
    f"**Response from separate Model API:** When USE_MODEL_API is enabled, the image is sent to the model service at `{settings.MODEL_SERVICE_URL}` and the response is returned from there."
    if settings.USE_MODEL_API
    else "Upload a medical image (JPG, JPEG or PNG only). Returns prediction and optional explanation heatmap."
)

@router.post(
    "/predict/{disease_type}",
    response_model=PredictionResponse,
    response_model_exclude_none=True,
    summary="Make Prediction",
    description=_predict_desc,
    status_code=status.HTTP_200_OK,
)
async def predict(
    disease_type: str,
    file: UploadFile = File(..., description="Image file: only .jpg, .jpeg or .png"),
    include_explanation: bool = Query(
        True,
        description="If true, response includes explanation heatmap (base64) and summary for the doctor",
    ),
):
    """
    Flow: Upload image → FastAPI → Model (runs prediction) → Return result to user.
    Validates file type (JPG, JPEG, PNG), then sends image to model and returns prediction.
    """
    available = service_manager.get_available_models()
    if disease_type not in available:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Unknown disease_type: {disease_type}. Available: {available}",
        )

    # File type: only .jpg, .jpeg, .png (and matching MIME type)
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Missing filename. Upload a file with extension .jpg, .jpeg or .png",
        )
    if not ImageValidator.validate_file_extension(file.filename):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid file type. Only JPG, JPEG and PNG are allowed.",
        )
    if not ImageValidator.validate_mime_type(file.content_type):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid content type. File must be a JPG, JPEG or PNG image.",
        )

    image_bytes = await file.read()
    if not ImageValidator.validate_file_size(len(image_bytes)):
        max_mb = ImageValidator.MAX_FILE_SIZE / (1024 * 1024)
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File too large. Maximum size is {max_mb:.1f} MB.",
        )

    is_valid, error_msg = ImageValidator.validate_image_content(image_bytes)
    if not is_valid:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=error_msg)

    # CLIP check: only retinal fundus images proceed to the model
    is_fundus, fundus_msg = is_retinal_fundus(image_bytes)
    if not is_fundus:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=fundus_msg or "Please upload a retinal fundus image.",
        )

    try:
        service = service_manager.get_service(disease_type)
        filename = file.filename or "image.jpg"
        result = await service.predict_from_bytes_async(
            image_bytes, include_explanation=include_explanation, filename=filename
        )
        data = result.to_dict()
        if settings.USE_MODEL_API:
            data["response_source"] = "model_api"
            data["model_service_url"] = settings.MODEL_SERVICE_URL
        return PredictionResponse(**data)
    except HTTPException:
        raise
    except httpx.ConnectError:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                f"Model service is not reachable at {settings.MODEL_SERVICE_URL}. "
                "Ensure the model service is running, or set USE_MODEL_API=False in .env to run the model in this app."
            ),
        )
    except httpx.TimeoutException:
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail=f"Model service did not respond in time ({settings.MODEL_SERVICE_TIMEOUT}s). Check {settings.MODEL_SERVICE_URL}",
        )
    except httpx.HTTPStatusError as e:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Model service error: {e.response.status_code} - {e.response.text[:200] if e.response.text else 'no body'}",
        )
    except httpx.RequestError as e:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Could not reach model service at {settings.MODEL_SERVICE_URL}: {str(e)}",
        )
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error processing image",
        )


_dr_shortcut_desc = (
    "Same as POST /predict/diabetic_retinopathy. Image must be JPG, JPEG or PNG. "
    f"Response is returned from the Model API at `{settings.MODEL_SERVICE_URL}` when USE_MODEL_API is enabled."
    if settings.USE_MODEL_API
    else "Same as POST /predict/diabetic_retinopathy. Image must be JPG, JPEG or PNG."
)

@router.post(
    "/predict/diabetic-retinopathy",
    response_model=PredictionResponse,
    response_model_exclude_none=True,
    summary="Diabetic Retinopathy (shortcut)",
    description=_dr_shortcut_desc,
    status_code=status.HTTP_200_OK,
)
async def predict_diabetic_retinopathy(
    file: UploadFile = File(..., description="Retinal fundus image: .jpg, .jpeg or .png only"),
    include_explanation: bool = Query(True, description="Include explanation heatmap for the doctor"),
):
    return await predict(disease_type="diabetic_retinopathy", file=file, include_explanation=include_explanation)