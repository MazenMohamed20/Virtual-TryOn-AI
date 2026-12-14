#!/usr/bin/env python3
"""Fetch the FASHN VTON v1.5 weights into a local folder.

    python scripts/download_weights.py --weights-dir ./weights

Downloads about 2 GB: the try-on model and the two DWPose ONNX files. The
human parser (~244 MB) downloads itself the first time the service runs and
lands in the Hugging Face cache, not in this folder.
"""

from __future__ import annotations

import argparse
import os
import sys

TRYON_REPO = "fashn-ai/fashn-vton-1.5"
DWPOSE_REPO = "fashn-ai/DWPose"
DWPOSE_FILES = ("yolox_l.onnx", "dw-ll_ucoco_384.onnx")


def main() -> int:
    parser = argparse.ArgumentParser(description="Download the FASHN VTON v1.5 weights.")
    parser.add_argument("--weights-dir", required=True, help="where to put them, e.g. ./weights")
    args = parser.parse_args()

    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print("huggingface_hub is missing. Run: pip install -r requirements.txt", file=sys.stderr)
        return 1

    weights_dir = os.path.abspath(args.weights_dir)
    os.makedirs(weights_dir, exist_ok=True)
    print(f"weights -> {weights_dir}")

    print("model.safetensors ...")
    hf_hub_download(repo_id=TRYON_REPO, filename="model.safetensors", local_dir=weights_dir)

    dwpose_dir = os.path.join(weights_dir, "dwpose")
    os.makedirs(dwpose_dir, exist_ok=True)
    for name in DWPOSE_FILES:
        print(f"dwpose/{name} ...")
        hf_hub_download(repo_id=DWPOSE_REPO, filename=name, local_dir=dwpose_dir)

    print("done. The human parser downloads itself on first run.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
