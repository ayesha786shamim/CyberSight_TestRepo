"""
CLIP-based check: ensure only retinal fundus images are passed to the disease model.
Zero-shot: compare image to retina vs non-retina text prompts; accept if combined
probability for retina prompts is above threshold.
"""
from typing import Tuple, Optional
import numpy as np

# PyTorch 2.6+ defaults to weights_only=True; open_clip checkpoints need weights_only=False.
# Patch both torch.load and torch.serialization.load so all code paths (including deps) use False.
def _patch_torch_load():
    import warnings
    import torch
    # Patch the real implementation so any "from torch.serialization import load" also gets it
    orig = getattr(torch.serialization, "load", None)
    if orig is None or getattr(orig, "_cybersight_patched", False):
        return
    def _patched(*args, **kwargs):
        kwargs["weights_only"] = False  # force override open_clip's explicit weights_only=True
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*TorchScript archive.*", category=UserWarning)
            return orig(*args, **kwargs)
    _patched._cybersight_patched = True
    torch.serialization.load = _patched
    torch.load = _patched


# Apply as soon as this module is imported, before open_clip or any dep calls torch.load.
_patch_torch_load()

_model = None
_preprocess = None
_tokenizer = None

# Number of retina (positive) prompts at the start of TEXT_PROMPTS.
NUM_RETINA_PROMPTS = 7
# Accept if sum of probabilities over retina prompts >= this.
FUNDUS_PROB_THRESHOLD = 0.35

TEXT_PROMPTS = [
    # ==== RETINA / POSITIVE CLASS ====
    "a high-resolution retinal fundus photograph showing the optic disc and macula",
    "an ophthalmology image of the human retina with visible blood vessels",
    "a medical retina scan used for diabetic retinopathy diagnosis",
    "a close-up photograph of the retina showing retinal structures",
    "a fundus image of the eye used by ophthalmologists for eye screening",
    "a color retinal image showing the optic nerve head and vascular network",
    "a retina image captured using fundus photography for medical examination",
    # ==== NON-RETINA / MEDICAL NEGATIVE CLASS ====
    "a chest X-ray image showing lungs and heart",
    "a brain MRI scan image for neurological examination",
    "an ultrasound image of the abdomen or liver",
    "a dermatology photo of skin lesions",
    "an X-ray of bones or skeletal structures",
    # ==== NON-RETINA / GENERAL IMAGES ====
    "a car or bus on the road",
    "a photograph of a dog or cat",
    "a selfie photo of a person",
    "a landscape photo of mountains or forests",
    "a picture of random household objects",
    "a street scene with cars and people",
    "an aerial drone photo of a city",
    "a product photograph from a store",
]


def _get_clip():
    """Load CLIP model and preprocess once (lazy). RN50-quickgelu matches OpenAI weights (no QuickGELU warning)."""
    global _model, _preprocess, _tokenizer
    if _model is None:
        _patch_torch_load()
        import warnings
        import torch
        import open_clip
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # QuickGELU / open_clip config warnings
            _model, _, _preprocess = open_clip.create_model_and_transforms(
                "RN50-quickgelu", pretrained="openai"
            )
        _tokenizer = open_clip.get_tokenizer("RN50")  # same tokenizer for RN50 / RN50-quickgelu
        _model.eval()
        _model = _model.to("cpu")
    return _model, _preprocess, _tokenizer


def is_retinal_fundus(image_bytes: bytes) -> Tuple[bool, Optional[str]]:
    """
    Use CLIP zero-shot to check if the image is a retinal fundus image.
    Returns (True, None) if it looks like fundus, (False, error_message) otherwise.
    """
    try:
        import torch
        from PIL import Image
        import cv2
    except ImportError as e:
        return False, f"Validation unavailable: {e}"

    try:
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            return False, "Invalid image format or corrupted file."
        pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

        model, preprocess, tokenizer = _get_clip()
        text_tokens = tokenizer(TEXT_PROMPTS)

        img_tensor = preprocess(pil_img).unsqueeze(0)
        with torch.no_grad():
            image_features = model.encode_image(img_tensor)
            text_features = model.encode_text(text_tokens)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            logits = (100.0 * image_features @ text_features.T).squeeze(0)
            probs = logits.softmax(dim=0).cpu().numpy()

        # Sum probability over retina (positive) prompts
        fundus_prob = float(probs[:NUM_RETINA_PROMPTS].sum())
        if fundus_prob >= FUNDUS_PROB_THRESHOLD:
            return True, None
        return False, "Please upload a retinal fundus image."
    except Exception as e:
        return False, f"Could not validate image: {str(e)}"
