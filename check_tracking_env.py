"""Print the model-stack versions that matter for SAM tracking/ReID."""

import importlib.util


def main():
    try:
        import torch

        print(f"torch: {torch.__version__}")
        print(f"torch cuda build: {torch.version.cuda}")
        print(f"torch cuda available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"torch cuda device: {torch.cuda.get_device_name(0)}")
    except Exception as exc:
        print(f"torch: failed to import ({type(exc).__name__}: {exc})")

    try:
        import transformers

        print(f"transformers: {transformers.__version__}")
    except Exception as exc:
        print(f"transformers: failed to import ({type(exc).__name__}: {exc})")

    for module_name in ("timm", "ultralytics", "cv2"):
        spec = importlib.util.find_spec(module_name)
        print(f"{module_name}: {'installed' if spec is not None else 'missing'}")

    try:
        from transformers import BlipForConditionalGeneration, CLIPModel

        print(f"CLIP/BLIP import: ok ({CLIPModel.__name__}, {BlipForConditionalGeneration.__name__})")
    except Exception as exc:
        print(f"CLIP/BLIP import: failed ({type(exc).__name__}: {exc})")


if __name__ == "__main__":
    main()
