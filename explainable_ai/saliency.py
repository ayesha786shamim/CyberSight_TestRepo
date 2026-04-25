"""
Explainable AI: ViT explanations on CPU.

Patch-level Grad-CAM on the last norm/block (retain_grad). Sparse top patches,
heavy smoothing on the low-res grid to avoid a 14x14 dot pattern, then JET overlay.
Input-gradient is only used if the patch map is empty.
"""
import base64
import math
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


def _gradcam_target_layer(backbone: torch.nn.Module) -> torch.nn.Module:
    """Layer whose token outputs we explain (norm preferred; else last block)."""
    if hasattr(backbone, "norm") and backbone.norm is not None:
        return backbone.norm
    if hasattr(backbone, "fc_norm") and backbone.fc_norm is not None:
        return backbone.fc_norm
    if hasattr(backbone, "blocks"):
        return backbone.blocks[-1]
    raise AttributeError("Backbone has no norm or blocks for Grad-CAM")


def _patch_cam_from_grad_act(
    patch_grad: torch.Tensor, patch_act: torch.Tensor
) -> torch.Tensor:
    """Per-patch sum_c grad_c * act_c, ReLU; if flat, use mean |grad| per patch."""
    cam = (patch_grad * patch_act).sum(dim=-1)
    cam = F.relu(cam)
    if cam.numel() > 0 and float(cam.max().item()) < 1e-18:
        cam = patch_grad.abs().mean(dim=-1)
        cam = cam - cam.min()
        m = float(cam.max().item())
        if m > 0:
            cam = cam / m
    return cam


def _norm01(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    lo, hi = float(a.min()), float(a.max())
    if hi <= lo + 1e-18:
        return np.zeros_like(a, dtype=np.float32)
    return ((a - lo) / (hi - lo)).astype(np.float32)


def _input_gradient_cam(x_grad: torch.Tensor) -> np.ndarray:
    """Mean absolute gradient over RGB -> (H, W)."""
    g = x_grad.abs().mean(dim=1, keepdim=False).squeeze(0)
    return g.detach().float().cpu().numpy()


def _sparsify_patch_grid(cam_map: np.ndarray) -> np.ndarray:
    """Keep only the strongest patches so the whole retina does not glow."""
    flat = cam_map.ravel().astype(np.float64)
    lo = float(np.percentile(flat, 68.0))
    p = np.maximum(cam_map.astype(np.float64) - lo, 0.0)
    mx = float(np.max(p))
    if mx > 1e-12:
        p = p / mx
        return p.astype(np.float32)
    lo = float(np.percentile(flat, 52.0))
    p = np.maximum(cam_map.astype(np.float64) - lo, 0.0)
    mx = float(np.max(p))
    if mx > 1e-12:
        p = p / mx
    return p.astype(np.float32)


def _patch_grid_to_fullres(cam_map: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Blur low-res patch map so upsampling does not look like a grid of dots."""
    sh, sw = cam_map.shape[:2]
    k = max(3, min((min(sh, sw) - 3) | 1, 11))
    p = cv2.GaussianBlur(cam_map.astype(np.float32), (k, k), k / 3.0)
    p = cv2.resize(p, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
    return p.astype(np.float32)


def _prepare_cam_display(cam_2d: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Smooth, suppress background, sharpen peaks so warm colours stay localized."""
    p = np.asarray(cam_2d, dtype=np.float32)
    if p.size == 0:
        return np.zeros((out_h, out_w), dtype=np.float32)

    if p.shape[0] != out_h or p.shape[1] != out_w:
        p = cv2.resize(p, (out_w, out_h), interpolation=cv2.INTER_LINEAR)

    k_fr = max(7, int(round(min(out_h, out_w) * 0.09)) | 1)
    k_fr = min(k_fr, 45)
    p = cv2.GaussianBlur(p, (k_fr, k_fr), k_fr / 4.0)

    flat = p.ravel()
    lo, hi = np.percentile(flat, [2.0, 99.0])
    if hi <= lo + 1e-12:
        lo, hi = float(flat.min()), float(flat.max())
    if hi <= lo + 1e-12:
        return np.zeros((out_h, out_w), dtype=np.float32)

    p = np.clip((p - lo) / (hi - lo), 0.0, 1.0)

    thr = float(np.percentile(p, 62.0))
    p = np.maximum(p - thr * 0.85, 0.0)
    mx = float(np.max(p))
    if mx > 1e-10:
        p = p / mx
    p = np.power(np.clip(p, 0.0, 1.0), 2.2)

    return p.astype(np.float32)


def _colormap_jet_rgb(importance_u8: np.ndarray) -> np.ndarray:
    """Classic JET colormap (BGR in OpenCV), returned as RGB for overlay."""
    heatmap_bgr = cv2.applyColorMap(importance_u8, cv2.COLORMAP_JET)
    return cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)


def generate_gradcam_heatmap(
    model: torch.nn.Module,
    img_tensor: torch.Tensor,
    predicted_class: int,
    img_rgb: np.ndarray,
    original_img_rgb: Optional[np.ndarray] = None,
) -> Tuple[str, Optional[str], str]:
    """
    Patch Grad-CAM with retain_grad; sparse + smoothed low-res map to avoid full-field heat.
    """
    model.eval()
    if not hasattr(model, "backbone"):
        raise TypeError("Model must have a .backbone for ViT Grad-CAM")

    target = _gradcam_target_layer(model.backbone)
    activations: Optional[torch.Tensor] = None

    def forward_hook(_module, _inp, out):
        nonlocal activations
        t = out[0] if isinstance(out, tuple) else out
        t.retain_grad()
        activations = t

    h_fwd = target.register_forward_hook(forward_hook)

    x = img_tensor.clone().detach()
    x.requires_grad_(True)

    try:
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = model(x)
            score = logits[0, predicted_class]
            score.backward()

        if activations is None:
            raise RuntimeError("Forward hook did not capture activations")

        act = activations
        g_layer = activations.grad
        if g_layer is None:
            g_layer = torch.zeros_like(act)

        if act.dim() != 3:
            raise RuntimeError("Expected token tensor (B, N, C)")

        n_prefix = int(getattr(model.backbone, "num_prefix_tokens", 1))
        patch_grad = g_layer[:, n_prefix:, :]
        patch_act = act[:, n_prefix:, :].detach()
        cam = _patch_cam_from_grad_act(patch_grad, patch_act)

        cam_1d = cam.squeeze(0).detach().float().cpu().numpy()
        n_patch = cam_1d.shape[0]
        side = int(round(math.sqrt(n_patch)))
        if side * side != n_patch:
            raise RuntimeError(f"Non-square patch count: {n_patch}")

        cam_map = cam_1d.reshape(side, side)
        cam_map = _sparsify_patch_grid(cam_map)

        h, w = img_rgb.shape[:2]
        fused = _patch_grid_to_fullres(cam_map, h, w)
        if float(np.max(fused)) < 1e-10:
            g_in = x.grad
            if g_in is None:
                fused = _norm01(cv2.resize(cam_1d.reshape(side, side), (w, h)))
            else:
                fused = _norm01(_input_gradient_cam(g_in))

        cam_display = _prepare_cam_display(fused, h, w)
        importance_u8 = np.clip(cam_display * 255.0, 0, 255).astype(np.uint8)
        heatmap_rgb = _colormap_jet_rgb(importance_u8)
        overlay_224 = cv2.addWeighted(
            img_rgb.astype(np.uint8), 0.5, heatmap_rgb.astype(np.uint8), 0.5, 0.0
        )

        if original_img_rgb is not None:
            overlay_final = _resize_to_match_original(overlay_224, original_img_rgb)
        else:
            overlay_final = overlay_224
        heatmap_b64 = _encode_rgb_to_base64_png(overlay_final)

        summary = (
            "Patch-based gradient heatmap: warmer colours mark regions that most influenced "
            "the predicted grade; cooler colours mark lower influence."
        )
        return heatmap_b64, None, summary
    finally:
        h_fwd.remove()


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
    Patch Grad-CAM heatmap on the ViT. One forward + backward.
    Returns (heatmap_b64, None, summary). Heatmap at original size when original_img_rgb provided.
    """
    try:
        return generate_gradcam_heatmap(
            model,
            img_tensor,
            predicted_class,
            img_rgb,
            original_img_rgb=original_img_rgb,
        )
    except Exception:
        return _placeholder_explanation(img_rgb, original_img_rgb)
