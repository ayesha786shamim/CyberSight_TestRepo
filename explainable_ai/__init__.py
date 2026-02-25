"""
Explainable AI (XAI) for CyberSight.

Provides model explanations (occlusion-based heatmap) so doctors can see
which image regions influenced the prediction. CPU-friendly, no backprop.
"""
from .saliency import generate_saliency_map_or_placeholder

__all__ = ["generate_saliency_map_or_placeholder"]
