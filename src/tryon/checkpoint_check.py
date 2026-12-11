
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_ROOT = PROJECT_ROOT / "external" / "IDM-VTON"

REQUIRED_FILES = {
    "DensePose": (
        "ckpt/densepose/model_final_162be9.pkl",
        100,
    ),
    "Human parsing ATR": (
        "ckpt/humanparsing/parsing_atr.onnx",
        100,
    ),
    "Human parsing LIP": (
        "ckpt/humanparsing/parsing_lip.onnx",
        100,
    ),
    "OpenPose": (
        "ckpt/openpose/ckpts/body_pose_model.pth",
        100,
    ),
    "IP-Adapter": (
        "ckpt/ip_adapter/ip-adapter-plus_sdxl_vit-h.bin",
        100,
    ),
}


def inspect_file(name: str, relative_path: str, minimum_mb: int) -> bool:
    path = MODEL_ROOT / relative_path

    if not path.is_file():
        print(f"MISSING | {name} | {relative_path}")
        return False

    size_mb = path.stat().st_size / (1024 * 1024)

    if size_mb < minimum_mb:
        print(
            f"INCOMPLETE? | {name} | "
            f"{size_mb:.2f} MB | {relative_path}"
        )
        return False

    print(f"FOUND | {name} | {size_mb:.2f} MB")
    return True


def main() -> None:
    print("Virtual-TryOn-AI: Model File Inspection")
    print("=" * 65)

    results = [
        inspect_file(name, path, minimum_mb)
        for name, (path, minimum_mb) in REQUIRED_FILES.items()
    ]

    print("=" * 65)
    print(f"Files passing size check: {sum(results)}/{len(results)}")
    print("Note: file size alone does not verify file integrity.")


if __name__ == "__main__":
    main()
