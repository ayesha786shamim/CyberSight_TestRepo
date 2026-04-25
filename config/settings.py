"""
Application and model configuration.

- Settings: API title, host, port, CORS, device (cpu), logging, etc. Override via .env.
- MODEL_REGISTRY: single place to add new diseases; each entry has model_path, class_names,
  interpretations, preprocessing (mean/std), etc. Routes and services read from here.
"""
import json
import os
from pathlib import Path
from typing import Dict, List, Any, Union
from pydantic_settings import BaseSettings
from pydantic import Field, field_validator

# Paths relative to this file: project root and default folder for .pth model files
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"


# -----------------------------------------------------------------------------
# Application settings (can override with environment variables or .env)
# -----------------------------------------------------------------------------

class Settings(BaseSettings):
    """API server, CORS, device, logging. DEVICE is always cpu for no-GPU deployment."""

    API_TITLE: str = "CyberSight Medical AI API"
    API_VERSION: str = "1.0.0"
    API_DESCRIPTION: str = "AI-powered medical image analysis for disease detection"

    HOST: str = Field(default="0.0.0.0", env="API_HOST")
    PORT: int = Field(default=8000, env="API_PORT")
    DEBUG: bool = Field(default=False, env="DEBUG")

    CORS_ORIGINS: List[str] = Field(
        default=["http://localhost:3000", "http://localhost:3001"],
        env="CORS_ORIGINS",
    )
    CORS_ALLOW_HF_SPACE: bool = Field(
        default=True,
        env="CORS_ALLOW_HF_SPACE",
        description="If True, also allow any origin matching *.hf.space (Hugging Face Spaces).",
    )

    @field_validator("CORS_ORIGINS", mode="before")
    @classmethod
    def parse_cors_origins(cls, v: Union[str, List[str]]) -> List[str]:
        if isinstance(v, list):
            return v
        if isinstance(v, str):
            s = v.strip()
            if s.startswith("["):
                try:
                    return json.loads(s)
                except json.JSONDecodeError:
                    pass
            return [o.strip() for o in s.split(",") if o.strip()]
        return ["http://localhost:3000", "http://localhost:3001"]

    MODELS_DIR: Path = Field(default=Path("./models"), env="MODELS_DIR")
    MAX_IMAGE_SIZE: int = Field(default=10 * 1024 * 1024, env="MAX_IMAGE_SIZE")
    SUPPORTED_IMAGE_FORMATS: List[str] = Field(
        default=[".jpg", ".jpeg", ".png"],
        env="SUPPORTED_IMAGE_FORMATS",
    )

    DEVICE: str = Field(default="cpu", env="DEVICE")

    # Model as separate service: when True, predictions are sent to MODEL_SERVICE_URL via API
    USE_MODEL_API: bool = Field(default=False, env="USE_MODEL_API")
    MODEL_SERVICE_URL: str = Field(
        default="http://localhost:8001",
        env="MODEL_SERVICE_URL",
        description="Base URL of the model service (e.g. http://model-service:8001)",
    )
    MODEL_SERVICE_TIMEOUT: int = Field(default=60, env="MODEL_SERVICE_TIMEOUT")

    LOG_LEVEL: str = Field(default="INFO", env="LOG_LEVEL")

    SECRET_KEY: str = Field(default="your-secret-key-change-in-production", env="SECRET_KEY")
    API_KEY_ENABLED: bool = Field(default=False, env="API_KEY_ENABLED")
    RATE_LIMIT_ENABLED: bool = Field(default=True, env="RATE_LIMIT_ENABLED")
    MAX_REQUESTS_PER_MINUTE: int = Field(default=20, env="MAX_REQUESTS_PER_MINUTE")

    # Azure SQL Database (ODBC 18). Set DATABASE_CONNECTION_STRING in .env with your password.
    DATABASE_CONNECTION_STRING: str = Field(
        default="",
        env="DATABASE_CONNECTION_STRING",
        description="ODBC connection string for Azure SQL (Driver 18); include Pwd=...",
    )
    JWT_ALGORITHM: str = Field(default="HS256", env="JWT_ALGORITHM")
    JWT_EXPIRE_MINUTES: int = Field(default=60 * 24, env="JWT_EXPIRE_MINUTES")  # 24 hours

    # Set-password flow: link in email points to frontend; token expires after N hours.
    FRONTEND_URL: str = Field(
        default="http://localhost:3000",
        env="FRONTEND_URL",
        description="Base URL of the frontend (for set-password link in email).",
    )
    SET_PASSWORD_TOKEN_EXPIRE_HOURS: int = Field(
        default=12,
        env="SET_PASSWORD_TOKEN_EXPIRE_HOURS",
        description="Hours until set-password token expires.",
    )

    # SMTP for sending "set your password" emails (e.g. Mailtrap, Ethereal, or real SMTP).
    SMTP_HOST: str = Field(default="", env="SMTP_HOST")
    SMTP_PORT: int = Field(default=587, env="SMTP_PORT")
    SMTP_USER: str = Field(default="", env="SMTP_USER")
    SMTP_PASSWORD: str = Field(default="", env="SMTP_PASSWORD")
    SMTP_FROM_EMAIL: str = Field(
        default="noreply@cybersight.local",
        env="SMTP_FROM_EMAIL",
        description="From address for transactional emails.",
    )

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = True
        extra = "ignore"


settings = Settings()
if _p := os.environ.get("PORT"):
    try:
        object.__setattr__(settings, "PORT", int(_p))
    except (ValueError, TypeError):
        pass

# -----------------------------------------------------------------------------
# Medical disclaimer (included with every prediction response).
# -----------------------------------------------------------------------------
MEDICAL_DISCLAIMER = (
    "This result is from an AI-assisted decision support tool only and is not a substitute "
    "for professional medical diagnosis or treatment; always seek qualified clinical care."
)


# -----------------------------------------------------------------------------
# Disease model registry: one dict entry per disease. Keys are used in URLs
# (e.g. /predict/diabetic_retinopathy). Adding a new disease = add one entry
# and put the .pth file in the models folder; no changes needed in routes or services.
# -----------------------------------------------------------------------------

def _diabetic_retinopathy_config() -> Dict[str, Any]:
    return {
        "model_name": "vit_base_patch16_224",
        "num_classes": 5,
        "img_size": 224,
        "class_names": ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"],
        "model_path": str(DEFAULT_MODELS_DIR / "DiabeticRetinopahyTrainedModel.pth"),
        "preprocessing": {
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
        },
        "interpretations": {
            0: "No signs of diabetic retinopathy detected. Regular eye checkups recommended.",
            1: "Mild diabetic retinopathy detected. Monitor regularly and control blood sugar.",
            2: "Moderate diabetic retinopathy. Requires medical attention and treatment plan.",
            3: "Severe diabetic retinopathy. Immediate ophthalmologist consultation needed.",
            4: "Proliferative diabetic retinopathy. Urgent medical intervention required!",
        },
        "severity_levels": {
            0: "low",
            1: "low",
            2: "medium",
            3: "high",
            4: "critical",
        },
    }


# Map disease_type (URL segment) -> full config (model_path, class_names, etc.)
MODEL_REGISTRY: Dict[str, Dict[str, Any]] = {
    "diabetic_retinopathy": _diabetic_retinopathy_config(),
    # "glaucoma": _glaucoma_config(),   # example for future
}


class ModelConfig:
    """Helper to get config or list of diseases from MODEL_REGISTRY."""

    @classmethod
    def get_model_config(cls, disease_type: str) -> Dict[str, Any]:
        """Return the config dict for this disease. Raises ValueError if not registered."""
        if disease_type not in MODEL_REGISTRY:
            raise ValueError(f"Unknown disease type: {disease_type}. Available: {list(MODEL_REGISTRY.keys())}")
        return MODEL_REGISTRY[disease_type].copy()

    @classmethod
    def get_available_models(cls) -> List[str]:
        """List of disease_type strings (e.g. ['diabetic_retinopathy']) for API discovery."""
        return list(MODEL_REGISTRY.keys())
