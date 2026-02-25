"""
Test script to verify prediction and Explainable AI (saliency heatmap) work.

Run from project root with:  python scripts/test_explainability.py

You need a real image file (JPG/PNG). Example:
  python scripts/test_explainability.py path/to/retinal_image.jpg

If no path is given, a small test image is created in memory (explanation may fail on CPU).
"""
import base64
import os
import sys
from pathlib import Path

# Project root on path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

# CPU only
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")


def main():
    image_path = sys.argv[1] if len(sys.argv) > 1 else None

    if image_path:
        path = Path(image_path)
        if not path.exists():
            print(f"File not found: {image_path}")
            sys.exit(1)
        image_bytes = path.read_bytes()
        print(f"Loaded image: {path} ({len(image_bytes)} bytes)")
    else:
        # Minimal in-memory PNG (224x224) so we don't need a file
        from PIL import Image
        import io
        img = Image.new("RGB", (224, 224), color=(120, 130, 140))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        image_bytes = buf.getvalue()
        print("Using in-memory test image (224x224). Use a real retinal image for best results.")

    from services import service_manager

    print("Running prediction with include_explanation=True ...")
    svc = service_manager.get_service("diabetic_retinopathy")
    result = svc.predict_from_bytes(image_bytes, include_explanation=True)

    print("\n--- Prediction ---")
    print(f"  Class: {result.predicted_label}")
    print(f"  Confidence: {result.confidence:.2%}")
    print(f"  Interpretation: {result.interpretation[:80]}...")

    if result.explanation_image_base64 and result.explanation_summary:
        print("\n--- Explainable AI: OK ---")
        print(f"  Summary: {result.explanation_summary[:80]}...")
        out_path = project_root / "explanation_heatmap.png"
        decoded = base64.b64decode(result.explanation_image_base64)
        out_path.write_bytes(decoded)
        print(f"  Heatmap saved to: {out_path}")
        print("  Open that file to see the saliency overlay.")
    else:
        print("\n--- Explainable AI: not returned ---")
        print("  (Saliency may fail on CPU; prediction still works.)")

    print("\nDone.")


if __name__ == "__main__":
    main()
