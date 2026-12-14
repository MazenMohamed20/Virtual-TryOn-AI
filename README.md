# Virtual Try-On AI

A virtual try-on project aimed at IDM-VTON, at the plumbing stage. What the repo does today is validate inputs and check the environment. The model itself is not connected, and `inference.py` stops with an explicit error instead of producing an image.

## What runs

| Script | What it does |
| --- | --- |
| `src/tryon/image_utils.py` | loads, prepares and saves images |
| `src/tryon/checkpoint_check.py` | looks for the five IDM-VTON checkpoint files and reports their size |
| `src/tryon/inference.py` | validates the person and garment images, checks CUDA, then stops |
| `test_image_utils.py` | loads both sample images, prepares the person to 768x1024 and saves a JPEG |

`inference.py` takes `--person`, `--garment`, `--steps` (default 30) and `--seed` (default 42). It rejects an image under 64 px on a side, prints the Python and PyTorch versions, requires CUDA, requires `external/IDM-VTON/inference.py` to exist, prints a summary of the inputs, and then raises `Model execution is not connected yet`.

## Image handling

`load_image` accepts jpg, jpeg, png and webp up to 20 MB, applies the EXIF orientation and returns RGB. `prepare_image` thumbnails to a target size with Lanczos, so proportions are kept. `save_image` writes JPEG at quality 95 or PNG, and creates the parent directory when it is missing.

## Checkpoints

`checkpoint_check.py` expects these under `external/IDM-VTON/`, each at least 100 MB:

| Component | Path |
| --- | --- |
| DensePose | `ckpt/densepose/model_final_162be9.pkl` |
| Human parsing ATR | `ckpt/humanparsing/parsing_atr.onnx` |
| Human parsing LIP | `ckpt/humanparsing/parsing_lip.onnx` |
| OpenPose | `ckpt/openpose/ckpts/body_pose_model.pth` |
| IP-Adapter | `ckpt/ip_adapter/ip-adapter-plus_sdxl_vit-h.bin` |

It prints `FOUND`, `MISSING` or `INCOMPLETE?` per file, then a count, and says itself that file size alone does not prove integrity.

## Vendored SMPLify

`mpips_smplify_public_v2/` is the public SMPLify code from the Max Planck Institute for Intelligent Systems, kept as it came: `fit_3d.py` plus `lib/` with the capsule body and chest models, the mixture prior, the robustifiers and sphere collisions. The `src/` code does not import it yet. It carries its own licence terms, and it needs the SMPL body model, which is downloaded after registration on the MPI site and is not included here.

## Run it

```bash
pip install -r requirements.txt
python src/tryon/checkpoint_check.py
python test_image_utils.py
python src/tryon/inference.py --person data/human/person.webp --garment data/garments/shirt.jpg
```

The first two run on CPU. `inference.py` stops on a machine without CUDA, by design.

## Layout

| Path | What is in it |
| --- | --- |
| `src/tryon/` | image utilities, checkpoint check, the inference entry point |
| `src/human/config.py` | empty, reserved for the body model configuration |
| `data/human/person.webp`, `data/garments/shirt.jpg` | the two sample inputs |
| `data/outputs/person_prepared.jpg` | output of `test_image_utils.py` |
| `mpips_smplify_public_v2/` | vendored SMPLify code |

## Limits

- No try-on result. The model pipeline is not connected and no output image is produced.
- `external/IDM-VTON` is not in the repo. The official IDM-VTON code and the checkpoints have to be fetched separately.
- `requirements.txt` lists floors, not tested pins: Pillow and torch, the two packages the code imports. torchvision and numpy are not imported anywhere yet; they belong to the IDM-VTON step that is not connected.
- `__pycache__` directories with `.pyc` files are committed. A `.gitignore` now covers them, so new ones are not added, but the committed copies are still in the repository.

