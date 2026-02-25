"""
Explainable AI: occlusion-based only (CPU-friendly, minimal forward passes).

One forward pass per grid cell: occlude each region and measure confidence drop.
Much faster than LIME on CPU (~25 passes for 5x5 grid vs 60+ for LIME).
"""
import base64
import numpy as np
import torch
import torch.nn.functional as F
import cv2
from typing import Tuple, Optional


def _encode_rgb_to_base64_png(img_rgb: np.ndarray) -> str:
    """Encode RGB numpy array (H, W, 3) to base64 PNG string."""
    _, buf = cv2.imencode(".png", cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))
    return base64.b64encode(buf.tobytes()).decode("utf-8")


def _resize_to_match_original(overlay_224: np.ndarray, original_img_rgb: np.ndarray) -> np.ndarray:
    """Resize overlay (224x224) to original image size for same-size display."""
    oh, ow = original_img_rgb.shape[:2]
    return cv2.resize(overlay_224, (ow, oh), interpolation=cv2.INTER_LINEAR)


def generate_occlusion_heatmap(
    model: torch.nn.Module,
    img_tensor: torch.Tensor,
    predicted_class: int,
    img_rgb: np.ndarray,
    grid_size: int = 5,
    original_img_rgb: Optional[np.ndarray] = None,
) -> Tuple[str, Optional[str], str]:
    """
    Occlusion-based explanation: mask each grid cell, run one forward pass per cell.
    Total passes = grid_size^2 + 1 (e.g. 26 for 5x5). Fast on CPU.
    """
    model.eval()
    h, w = img_rgb.shape[:2]
    ph, pw = h // grid_size, w // grid_size

    with torch.no_grad():
        out = model(img_tensor)
        probs = F.softmax(out, dim=1)
        baseline_prob = probs[0, predicted_class].item()

    importance = np.zeros((grid_size, grid_size), dtype=np.float32)
    for i in range(grid_size):
        for j in range(grid_size):
            occluded = img_tensor.clone()
            y1, y2 = i * ph, min((i + 1) * ph, h)
            x1, x2 = j * pw, min((j + 1) * pw, w)
            occluded[0, :, y1:y2, x1:x2] = 0.0
            with torch.no_grad():
                out_occ = model(occluded)
                probs_occ = F.softmax(out_occ, dim=1)
                occ_prob = probs_occ[0, predicted_class].item()
            importance[i, j] = baseline_prob - occ_prob

    importance = np.maximum(importance, 0)
    if importance.max() > 0:
        importance_u8 = (importance / importance.max() * 255).astype(np.uint8)
    else:
        importance_u8 = np.zeros((grid_size, grid_size), dtype=np.uint8)

    importance_upsampled = cv2.resize(
        importance_u8.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR
    ).astype(np.uint8)
    heatmap = cv2.applyColorMap(importance_upsampled, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    overlay_224 = (0.5 * img_rgb.astype(np.float32) + 0.5 * heatmap_rgb.astype(np.float32)).astype(np.uint8)

    if original_img_rgb is not None:
        overlay_final = _resize_to_match_original(overlay_224, original_img_rgb)
    else:
        overlay_final = overlay_224
    heatmap_b64 = _encode_rgb_to_base64_png(overlay_final)

    summary = (
        "The heatmap indicates which image regions contributed most to this prediction. "
        "Warmer colours (red, orange) denote higher contribution; cooler colours denote lower contribution."
    )
    return heatmap_b64, None, summary


def _placeholder_explanation(
    img_rgb: np.ndarray, original_img_rgb: Optional[np.ndarray] = None
) -> Tuple[str, Optional[str], str]:
    """Return a placeholder image and message when explanation cannot be computed."""
    h, w = img_rgb.shape[:2]
    canvas = np.full((h, w, 3), 248, dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    fs = min(h, w) / 320.0
    thickness = max(1, int(fs * 1.5))
    line1 = "Explanation unavailable"
    line2 = "for this result"
    (tw1, th1), _ = cv2.getTextSize(line1, font, fs, thickness)
    (tw2, th2), _ = cv2.getTextSize(line2, font, fs, thickness)
    x1 = (w - tw1) // 2
    x2 = (w - tw2) // 2
    y1 = (h - th2) // 2 - int(th1 * 0.6)
    y2 = (h + th2) // 2
    cv2.putText(canvas, line1, (x1, y1), font, fs, (100, 100, 100), thickness, cv2.LINE_AA)
    cv2.putText(canvas, line2, (x2, y2), font, fs, (100, 100, 100), thickness, cv2.LINE_AA)
    if original_img_rgb is not None:
        canvas = _resize_to_match_original(canvas, original_img_rgb)
    b64 = _encode_rgb_to_base64_png(canvas)
    summary = (
        "Explanation could not be generated for this result. "
        "The prediction above remains valid."
    )
    return b64, None, summary


def generate_saliency_map_or_placeholder(
    model: torch.nn.Module,
    img_tensor: torch.Tensor,
    predicted_class: int,
    img_rgb: np.ndarray,
    original_img_rgb: Optional[np.ndarray] = None,
) -> Tuple[str, Optional[str], str]:
    """
    Use occlusion only: 5x5 grid = 26 forward passes. Fast on CPU (~30–90 s).
    Returns (heatmap_b64, None, summary). Heatmap at original size when original_img_rgb provided.
    """
    try:
        return generate_occlusion_heatmap(
            model,
            img_tensor,
            predicted_class,
            img_rgb,
            grid_size=5,
            original_img_rgb=original_img_rgb,
        )
    except Exception:
        return _placeholder_explanation(img_rgb, original_img_rgb)
