"""
Explainable AI (XAI) for CyberSight.

Provides Grad-CAM style heatmaps (ViT patch-level) so doctors can see which image
regions influenced the prediction. Runs on CPU.
"""
from .saliency import generate_saliency_map_or_placeholder

__all__ = ["generate_saliency_map_or_placeholder"]
