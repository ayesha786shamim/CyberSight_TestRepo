"""
API request/response schemas (Pydantic models).

PredictionResponse includes optional Explainable AI fields when the doctor
requests an explanation: heatmap image (base64) and short summary text.
"""
from pydantic import BaseModel, Field
from typing import Dict, List, Optional


# --- Health & discovery ---

class HealthCheckResponse(BaseModel):
    """GET /api/v1/ response: API status and list of available models."""
    status: str
    timestamp: str
    version: str
    available_models: List[str]


class ModelInfoResponse(BaseModel):
    """GET /api/v1/models/{disease_type}: model details (classes, image size, etc.)."""
    disease_type: str
    model_name: str
    num_classes: int
    class_names: List[str]
    image_size: int
    device: str


class AvailableModelsResponse(BaseModel):
    """GET /api/v1/models: list of disease types that can be predicted."""
    models: List[str]
    count: int


# --- Prediction ---

class PredictionMetadata(BaseModel):
    """When the prediction was made and how long it took."""
    timestamp: str
    processing_time_ms: float
    model_version: str


class PredictionDetails(BaseModel):
    """The predicted class, label, confidence, and severity level."""
    class_id: int
    class_name: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    severity: str


class PredictionResponse(BaseModel):
    """
    POST /predict/{disease_type} response. Always includes prediction, probabilities,
    interpretation, and medical disclaimer. When include_explanation=true, also
    includes explanation image (base64 PNG heatmap) and explanation_summary.
    When the app uses a separate model service (USE_MODEL_API=true), response_source
    and model_service_url are set so the client can see the prediction came from that service.
    """
    disease_type: str
    prediction: PredictionDetails
    probabilities: Dict[str, float]
    interpretation: str
    metadata: PredictionMetadata
    disclaimer: str  # Structured medical disclaimer (see MEDICAL_DISCLAIMER in config)
    explanation_image_base64: Optional[str] = None
    explanation_summary: Optional[str] = None
    # Set when prediction is returned from the separate model service
    response_source: Optional[str] = Field(
        None,
        description="When 'model_api', this response was returned from the separate Model API service.",
    )
    model_service_url: Optional[str] = Field(
        None,
        description="Base URL of the model service that produced this prediction (when response_source is 'model_api').",
    )


# --- Errors ---

class ErrorResponse(BaseModel):
    error: str
    detail: Optional[str] = None
    timestamp: str


class ValidationErrorResponse(BaseModel):
    error: str
    detail: str
    timestamp: str
    validation_errors: Optional[List[Dict]] = None


# --- Auth ---

class LoginRequest(BaseModel):
    email: str
    password: str


class LoginResponse(BaseModel):
    name: str
    email: str
    role: str  # "doctor" | "admin"
    access_token: str
    token_type: str = "bearer"


# --- Admin / Doctors (CRUD) ---

class DoctorCreate(BaseModel):
    first_name: str
    last_name: str
    email: str
    role: str = "Doctor"  # "Doctor" or "Administrator"
    # No password: system sends "set your password" email with one-time link (12h token).


class DoctorUpdate(BaseModel):
    first_name: Optional[str] = None
    last_name: Optional[str] = None
    email: Optional[str] = None
    password: Optional[str] = None
    is_active: Optional[bool] = None


class DoctorResponse(BaseModel):
    doctor_id: int
    first_name: str
    last_name: str
    name: str
    email: str
    is_active: bool
    status: str  # "active" | "blocked"
    created_at: Optional[str] = None
    roles: Optional[List[str]] = None


# --- Set password (invite flow) ---

class SetPasswordRequest(BaseModel):
    token: str
    new_password: str = Field(..., min_length=6)


class ValidateSetPasswordTokenRequest(BaseModel):
    token: str


class ValidateSetPasswordTokenResponse(BaseModel):
    valid: bool
    email: Optional[str] = None  # Set when valid so UI can show "Set password for ..."


class ForgotPasswordRequest(BaseModel):
    email: str


__all__ = [
    "HealthCheckResponse",
    "ModelInfoResponse",
    "AvailableModelsResponse",
    "PredictionMetadata",
    "PredictionDetails",
    "PredictionResponse",
    "ErrorResponse",
    "ValidationErrorResponse",
    "LoginRequest",
    "LoginResponse",
    "DoctorCreate",
    "DoctorUpdate",
    "DoctorResponse",
    "SetPasswordRequest",
    "ValidateSetPasswordTokenRequest",
    "ValidateSetPasswordTokenResponse",
    "ForgotPasswordRequest",
]
