import cv2
import numpy as np
import torch
from torchvision import transforms
from typing import Tuple, Optional
from pathlib import Path


# Allowed file extensions for doctor uploads 
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
# MIME types we accept; used to reject renamed non-image files
ALLOWED_MIME_TYPES = {"image/jpeg", "image/jpg", "image/png"}
# Max upload size (10 MB) and min/max image dimensions in pixels
MAX_FILE_SIZE = 10 * 1024 * 1024
MIN_IMAGE_SIZE = 50
MAX_IMAGE_SIZE = 4096


class ImagePreprocessor:
    """
    Prepares images for the model: resize to model input size, normalize with
    ImageNet stats (same as during training). Used for both file path and bytes.
    """

    def __init__(self, img_size: int = 224, mean: list = None, std: list = None):
        self.img_size = img_size
        self.mean = mean or [0.485, 0.456, 0.406]
        self.std = std or [0.229, 0.224, 0.225]
        self.normalize = transforms.Normalize(mean=self.mean, std=self.std)

    def load_image_from_path(self, image_path: str) -> np.ndarray:
        """Load image from disk as RGB numpy array."""
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Could not load image from {image_path}")
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def load_image_from_bytes(self, image_bytes: bytes) -> np.ndarray:
        """Decode uploaded bytes into RGB numpy array. Raises if not a valid image."""
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Could not decode image from bytes")
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def preprocess_image(self, img_rgb: np.ndarray) -> Tuple[torch.Tensor, np.ndarray]:
        """
        Resize to model input size, normalize to [0,1], apply ImageNet normalization,
        convert to tensor (1, 3, H, W). Returns (tensor for model, resized RGB for viz).
        """
        img_resized = cv2.resize(img_rgb, (self.img_size, self.img_size))
        img_normalized = img_resized.astype(np.float32) / 255.0
        img_tensor = torch.from_numpy(img_normalized).permute(2, 0, 1)
        img_tensor = self.normalize(img_tensor)
        img_tensor = img_tensor.unsqueeze(0)
        return img_tensor, img_resized

    def process_from_path(self, image_path: str) -> Tuple[torch.Tensor, np.ndarray]:
        """Load from path and preprocess."""
        img_rgb = self.load_image_from_path(image_path)
        return self.preprocess_image(img_rgb)

    def process_from_bytes(self, image_bytes: bytes) -> Tuple[torch.Tensor, np.ndarray]:
        """Load from bytes (API upload) and preprocess."""
        img_rgb = self.load_image_from_bytes(image_bytes)
        return self.preprocess_image(img_rgb)


class ImageValidator:
    """
    Validates doctor uploads: only JPG, JPEG, PNG,
    file size, and that the content actually decodes as an image with valid dimensions.
    """

    ALLOWED_EXTENSIONS = ALLOWED_EXTENSIONS
    ALLOWED_MIME_TYPES = ALLOWED_MIME_TYPES
    MAX_FILE_SIZE = MAX_FILE_SIZE
    MIN_IMAGE_SIZE = MIN_IMAGE_SIZE
    MAX_IMAGE_SIZE = MAX_IMAGE_SIZE

    @classmethod
    def validate_file_extension(cls, filename: str) -> bool:
        """True if filename has an allowed extension (.jpg, .jpeg, .png)."""
        ext = Path(filename).suffix.lower()
        return ext in cls.ALLOWED_EXTENSIONS

    @classmethod
    def validate_mime_type(cls, content_type: Optional[str]) -> bool:
        """
        True if Content-Type is an allowed image type. Use this with the upload's
        content_type to reject e.g. .exe renamed to .jpg. None/empty treated as invalid.
        """
        if not content_type:
            return False
        # Strip parameters (e.g. "image/jpeg; charset=utf-8" -> "image/jpeg")
        mime = content_type.split(";")[0].strip().lower()
        return mime in cls.ALLOWED_MIME_TYPES

    @classmethod
    def validate_file_size(cls, file_size: int) -> bool:
        """True if 0 < file_size <= MAX_FILE_SIZE (10 MB)."""
        return 0 < file_size <= cls.MAX_FILE_SIZE

    @classmethod
    def validate_image_dimensions(cls, img: np.ndarray) -> bool:
        """True if width and height are within MIN and MAX image size."""
        height, width = img.shape[:2]
        return (
            cls.MIN_IMAGE_SIZE <= width <= cls.MAX_IMAGE_SIZE
            and cls.MIN_IMAGE_SIZE <= height <= cls.MAX_IMAGE_SIZE
        )

    @classmethod
    def validate_image_content(cls, image_bytes: bytes) -> Tuple[bool, Optional[str]]:
        """
        Decode bytes as image and check dimensions. Returns (is_valid, error_message).
        Used to ensure the file is really an image and not a renamed non-image file.
        """
        try:
            nparr = np.frombuffer(image_bytes, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if img is None:
                return False, "Invalid image format or corrupted file. Use JPG, JPEG, or PNG."
            if not cls.validate_image_dimensions(img):
                return False, (
                    f"Image dimensions must be between {cls.MIN_IMAGE_SIZE}x{cls.MIN_IMAGE_SIZE} "
                    f"and {cls.MAX_IMAGE_SIZE}x{cls.MAX_IMAGE_SIZE} pixels."
                )
            return True, None
        except Exception as e:
            return False, f"Error validating image: {str(e)}"


def create_preprocessor(disease_type: str) -> ImagePreprocessor:
    """Build preprocessor for a disease type using its config (image size, mean, std)."""
    from config import ModelConfig
    config = ModelConfig.get_model_config(disease_type)
    return ImagePreprocessor(
        img_size=config["img_size"],
        mean=config["preprocessing"]["mean"],
        std=config["preprocessing"]["std"],
    )
