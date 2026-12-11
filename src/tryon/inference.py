
from pathlib import Path
import argparse
import sys

import torch
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[2]
IDM_VTON_ROOT = PROJECT_ROOT / "external" / "IDM-VTON"

PERSON_IMAGE = PROJECT_ROOT / "data" / "human" / "person.webp"
GARMENT_IMAGE = PROJECT_ROOT / "data" / "garments" / "shirt.jpg"
OUTPUT_DIR = PROJECT_ROOT / "data" / "outputs"


def validate_image(path: Path, label: str) -> Image.Image:
    if not path.is_file():
        raise FileNotFoundError(f"{label} image not found: {path}")

    try:
        with Image.open(path) as image:
            image.load()
            result = image.convert("RGB")
    except Exception as exc:
        raise ValueError(f"Cannot read {label} image: {path}") from exc

    if result.width < 64 or result.height < 64:
        raise ValueError(f"{label} image is too small: {result.size}")

    print(f"{label}: {result.width}x{result.height}")
    return result


def check_environment() -> None:
    print(f"Python: {sys.executable}")
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable in this Python environment. "
            "Activate .venv-vton and install the compatible CUDA "
            "build of PyTorch before running inference."
        )

    print(f"GPU: {torch.cuda.get_device_name(0)}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Virtual-TryOn-AI inference entry point"
    )
    parser.add_argument("--person", type=Path, default=PERSON_IMAGE)
    parser.add_argument("--garment", type=Path, default=GARMENT_IMAGE)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.steps < 1:
        parser.error("--steps must be at least 1")

    person = validate_image(args.person, "Person")
    garment = validate_image(args.garment, "Garment")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\n--- Environment ---")
    check_environment()

    if not (IDM_VTON_ROOT / "inference.py").is_file():
        raise FileNotFoundError(
            f"Official IDM-VTON inference script not found: {IDM_VTON_ROOT}"
        )

    print("\n--- Input validation complete ---")
    print(f"Person image: {args.person.resolve()}")
    print(f"Garment image: {args.garment.resolve()}")
    print(f"Output directory: {OUTPUT_DIR.resolve()}")
    print(f"Requested inference steps: {args.steps}")
    print(f"Random seed: {args.seed}")
    print(f"Input dimensions: person={person.size}, garment={garment.size}")

    raise RuntimeError(
        "Model execution is not connected yet. "
        "The official IDM-VTON pipeline requires pose, mask, "
        "garment preprocessing and model components. "
        "No output image was generated."
    )


if __name__ == "__main__":
    main()
