"""
Prediction service: load models and run inference. Supports optional
Explainable AI (saliency heatmap) for doctor-facing responses.
Works with any disease type in config.MODEL_REGISTRY.

When USE_MODEL_API is True, prediction is delegated to a separate model service
via API (see model_api_client.py); no local model is loaded.
"""
import asyncio
import torch
import numpy as np
from typing import Dict, List, Optional, Union
from dataclasses import dataclass
from datetime import datetime

from models import create_model_for_disease
from utils import create_preprocessor
from explainable_ai import generate_saliency_map_or_placeholder
from config import ModelConfig, settings, MEDICAL_DISCLAIMER


@dataclass
class PredictionResult:
    """Single prediction plus optional XAI explanation for the doctor."""
    disease_type: str
    predicted_class: int
    predicted_label: str
    confidence: float
    all_probabilities: Dict[str, float]
    severity_level: str
    interpretation: str
    timestamp: str
    processing_time_ms: float
    explanation_image_base64: Optional[str] = None
    explanation_summary: Optional[str] = None

    def to_dict(self) -> dict:
        """Build dict for PredictionResponse; includes disclaimer and explanation if present."""
        out = {
            "disease_type": self.disease_type,
            "prediction": {
                "class_id": self.predicted_class,
                "class_name": self.predicted_label,
                "confidence": round(self.confidence, 4),
                "severity": self.severity_level,
            },
            "probabilities": {k: round(v, 4) for k, v in self.all_probabilities.items()},
            "interpretation": self.interpretation,
            "metadata": {
                "timestamp": self.timestamp,
                "processing_time_ms": round(self.processing_time_ms, 2),
                "model_version": "1.0.0",
            },
            "disclaimer": MEDICAL_DISCLAIMER,
        }
        if self.explanation_image_base64 is not None:
            out["explanation_image_base64"] = self.explanation_image_base64
        if self.explanation_summary is not None:
            out["explanation_summary"] = self.explanation_summary
        return out


class PredictionService:
    """
    Service for running model inference and generating predictions
    """
    
    def __init__(self, disease_type: str):
        """
        Initialize prediction service for a specific disease
        
        Args:
            disease_type: Type of disease detection model to use
        """
        self.disease_type = disease_type
        self.config = ModelConfig.get_model_config(disease_type)

        self.model = create_model_for_disease(disease_type, device=settings.DEVICE)

        # Initialize preprocessor
        self.preprocessor = create_preprocessor(disease_type)
        
        # Extract config details
        self.class_names = self.config["class_names"]
        self.num_classes = self.config["num_classes"]
        self.interpretations = self.config["interpretations"]
        self.severity_levels = self.config["severity_levels"]
    
    def predict_from_bytes(
        self, image_bytes: bytes, include_explanation: bool = True
    ) -> PredictionResult:
        """
        Run prediction on uploaded image bytes. If include_explanation is True,
        generates heatmap and (when available) patch-outline image at original size.
        """
        start_time = datetime.now()
        try:
            img_rgb_orig = self.preprocessor.load_image_from_bytes(image_bytes)
            img_tensor, img_rgb = self.preprocessor.preprocess_image(img_rgb_orig)
            img_tensor = img_tensor.to("cpu")

            with torch.no_grad():
                outputs = self.model(img_tensor)
                probabilities = torch.softmax(outputs, dim=1)
                predicted_class = torch.argmax(probabilities, dim=1).item()
                confidence = probabilities[0, predicted_class].item()

            all_probs = probabilities[0].cpu().numpy()
            processing_time = (datetime.now() - start_time).total_seconds() * 1000

            result = self._create_prediction_result(
                predicted_class=predicted_class,
                confidence=confidence,
                all_probs=all_probs,
                processing_time_ms=processing_time,
            )

            if include_explanation:
                heatmap_b64, _, summary = generate_saliency_map_or_placeholder(
                    self.model,
                    img_tensor,
                    predicted_class,
                    img_rgb,
                    original_img_rgb=img_rgb_orig,
                )
                result.explanation_image_base64 = heatmap_b64
                result.explanation_summary = summary

            return result
        except Exception:
            raise
    
    def predict_from_path(self, image_path: str) -> PredictionResult:
        """
        Run prediction on image from file path
        
        Args:
            image_path: Path to image file
            
        Returns:
            PredictionResult object
        """
        start_time = datetime.now()
        
        try:
            # Preprocess image
            img_tensor, img_rgb = self.preprocessor.process_from_path(image_path)
            img_tensor = img_tensor.to("cpu")
            
            # Run inference
            with torch.no_grad():
                outputs = self.model(img_tensor)
                probabilities = torch.softmax(outputs, dim=1)
                predicted_class = torch.argmax(probabilities, dim=1).item()
                confidence = probabilities[0, predicted_class].item()
            
            # Get all class probabilities
            all_probs = probabilities[0].cpu().numpy()
            
            # Calculate processing time
            processing_time = (datetime.now() - start_time).total_seconds() * 1000
            
            # Create result
            result = self._create_prediction_result(
                predicted_class=predicted_class,
                confidence=confidence,
                all_probs=all_probs,
                processing_time_ms=processing_time
            )
            
            return result
        except Exception:
            raise

    def _create_prediction_result(self,
                                   predicted_class: int,
                                   confidence: float,
                                   all_probs: np.ndarray,
                                   processing_time_ms: float) -> PredictionResult:
        """
        Create PredictionResult object from raw predictions
        """
        # Create probability dictionary
        prob_dict = {
            class_name: float(prob) 
            for class_name, prob in zip(self.class_names, all_probs)
        }
        
        # Get predicted label
        predicted_label = self.class_names[predicted_class]
        
        # Get severity level
        severity = self.severity_levels.get(predicted_class, "unknown")
        
        # Get interpretation
        interpretation = self.interpretations.get(
            predicted_class, 
            "No interpretation available"
        )
        
        # Create result
        result = PredictionResult(
            disease_type=self.disease_type,
            predicted_class=predicted_class,
            predicted_label=predicted_label,
            confidence=confidence,
            all_probabilities=prob_dict,
            severity_level=severity,
            interpretation=interpretation,
            timestamp=datetime.now().isoformat(),
            processing_time_ms=processing_time_ms
        )
        
        return result
    
    def get_model_info(self) -> Dict:
        """Get information about the loaded model"""
        return {
            "disease_type": self.disease_type,
            "model_name": self.config["model_name"],
            "num_classes": self.num_classes,
            "class_names": self.class_names,
            "image_size": self.config["img_size"],
            "device": settings.DEVICE
        }

    async def predict_from_bytes_async(
        self,
        image_bytes: bytes,
        include_explanation: bool = True,
        filename: str = "image.jpg",
    ) -> PredictionResult:
        """Async entrypoint: run local inference in a thread so the event loop is not blocked."""
        return await asyncio.to_thread(
            self.predict_from_bytes, image_bytes, include_explanation
        )

    async def get_model_info_async(self) -> Dict:
        """Async entrypoint for model info (same as get_model_info for local service)."""
        return self.get_model_info()


class RemotePredictionService:
    """
    Prediction facade that delegates to the model service via API.
    Used when USE_MODEL_API is True (model deployed as a separate service).
    """

    def __init__(self, disease_type: str):
        from .model_api_client import ModelApiClient
        self.disease_type = disease_type
        self._client = ModelApiClient()

    async def predict_from_bytes_async(
        self, image_bytes: bytes, include_explanation: bool = True, filename: str = "image.jpg"
    ) -> PredictionResult:
        """Send image to model service via API and return prediction."""
        return await self._client.predict(
            self.disease_type,
            image_bytes,
            filename=filename,
            include_explanation=include_explanation,
        )

    async def get_model_info_async(self) -> Dict:
        """Fetch model info from the model service API."""
        return await self._client.get_model_info(self.disease_type)


class PredictionServiceManager:
    """Holds one prediction service per registered disease type (local or remote via API)."""

    def __init__(self):
        self._services: Dict[str, Union[PredictionService, "RemotePredictionService"]] = {}

    def get_service(self, disease_type: str) -> Union[PredictionService, "RemotePredictionService"]:
        """Get or create the prediction service for this disease type."""
        if disease_type not in self._services:
            if settings.USE_MODEL_API:
                self._services[disease_type] = RemotePredictionService(disease_type)
            else:
                self._services[disease_type] = PredictionService(disease_type)
        return self._services[disease_type]

    def get_available_models(self) -> List[str]:
        """Get list of available disease detection models"""
        return ModelConfig.get_available_models()

    def preload_models(self, disease_types: List[str] = None):
        """Load all (or given) disease models so first request is fast. No-op when USE_MODEL_API is True."""
        if settings.USE_MODEL_API:
            return
        if disease_types is None:
            disease_types = self.get_available_models()
        for disease_type in disease_types:
            self.get_service(disease_type)


# Global service manager instance
service_manager = PredictionServiceManager()