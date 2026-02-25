"""
Vision Transformer (ViT) model and loader for diabetic retinopathy (and other diseases).

- PretrainedViTClassifier: ViT backbone (timm) + custom classification head; input 224x224 RGB.
- ModelLoader: loads .pth checkpoints from disk, caches by disease type, always on CPU.
- create_model_for_disease(): entry point used by the prediction service; reads config from MODEL_REGISTRY.
"""
import torch
import torch.nn as nn
import timm
from typing import Dict
from pathlib import Path


class PretrainedViTClassifier(nn.Module):
    """
    ViT-based classifier: backbone (patch16 224) + linear head. Architecture must
    match the one used during training (e.g. same num_classes, head layout).
    """

    def __init__(
        self,
        model_name: str = "vit_base_patch16_224",
        num_classes: int = 5,
        pretrained: bool = False,
    ):
        super(PretrainedViTClassifier, self).__init__()
        # Backbone without classification head (num_classes=0); we use our own head
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,
        )
        self.feature_dim = self.backbone.num_features
        # Custom head (must match the one used when training the .pth)
        self.classifier = nn.Sequential(
            nn.Linear(self.feature_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Input (batch, 3, 224, 224) -> logits (batch, num_classes)."""
        features = self.backbone(x)
        return self.classifier(features)

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return backbone features (e.g. for visualization)."""
        return self.backbone(x)


class ModelLoader:
    """
    Loads .pth checkpoints from disk and caches them by key (e.g. disease_type).
    Always uses CPU (map_location="cpu") so GPU-saved checkpoints work without CUDA.
    """

    def __init__(self, device: str = "cpu"):
        self.device = torch.device("cpu")
        self._model_cache: Dict[str, nn.Module] = {}
    
    def load_model(
        self,
        model_path: str,
        model_name: str = "vit_base_patch16_224",
        num_classes: int = 5,
        cache_key: str = None,
    ) -> nn.Module:
        """
        Load model from .pth file. Handles both raw state_dict and dicts with
        "state_dict" or "model" key; strips "module." prefix for DataParallel checkpoints.
        """
        cache_key = cache_key or model_path
        if cache_key in self._model_cache:
            return self._model_cache[cache_key]

        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")

        model = PretrainedViTClassifier(
            model_name=model_name,
            num_classes=num_classes,
            pretrained=False,
        )

        checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
        if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        elif isinstance(checkpoint, dict) and "model" in checkpoint:
            state_dict = checkpoint["model"]
        else:
            state_dict = checkpoint
        state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
        model.load_state_dict(state_dict, strict=False)

        model = model.to(self.device)
        model.eval()
        self._model_cache[cache_key] = model
        return model
    
    def clear_cache(self):
        """Clear the model cache to free memory"""
        self._model_cache.clear()
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()
    
    def get_cached_models(self) -> list:
        """Get list of cached model keys"""
        return list(self._model_cache.keys())


def create_model_for_disease(disease_type: str, device: str = "cpu") -> nn.Module:
    """
    Load the model for the given disease_type from MODEL_REGISTRY config.
    Used by the prediction service; device is forced to cpu in ModelLoader.
    """
    from config import ModelConfig

    config = ModelConfig.get_model_config(disease_type)
    loader = ModelLoader(device=device)
    
    model = loader.load_model(
        model_path=config["model_path"],
        model_name=config["model_name"],
        num_classes=config["num_classes"],
        cache_key=disease_type
    )
    
    return model
