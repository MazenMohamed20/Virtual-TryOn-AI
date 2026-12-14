![VELQORA Virtual Try-On](assets/hero.svg)

A virtual try-on that leaves the person alone. Give it a photo of a person and a photo of a garment, and it returns the same person wearing that garment, with a number that measures how much of the person it left untouched. Runs on one consumer GPU, behind a FastAPI service with a page anyone can use.

## The visual proof

![The page doing one try-on](assets/demo.gif)

Drop both photos, press Try on, slide between before and after. That is the whole interface.

![The same person photo and the same garment photo, before and after](assets/before-after.png)

Left: the person photo, unchanged. Right: what the model returned for the same photo and the same black tee. Face, hair, hands, jeans, background and pose are the same; the garment is the only thing that changed. That result is a real run of the model, not a mockup.

## Quickstart on Windows

Three steps, PowerShell. Python 3.11 or 3.12, 64-bit, about 6 GB of disk.

```powershell
git clone https://github.com/MazenMohamed20/Virtual-TryOn-AI.git
cd Virtual-TryOn-AI
py -3.12 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

```powershell
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

```powershell
python scripts/download_weights.py --weights-dir .\weights
python app.py
```

Then open <http://127.0.0.1:8000>.

**The torch line has to come first.** PyPI's Windows torch wheel is CPU-only; the CUDA build lives on the index above, and installing it first means `requirements.txt` leaves it alone. Check it worked before going further:

```powershell
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

That must print `True NVIDIA GeForce RTX 3060`. If it prints `False`, the CPU build landed and the torch line needs running again.

The weights are about 2.3 GB. On first use the service also pulls its three small input-check models and the human parser, roughly another 1 GB. A try-on then takes roughly 40 to 90 seconds per image on a 12 GB 3060; that is an estimate, and every response reports the real inference time and peak VRAM.

## How it works

![How a request moves: browser, FastAPI, the two gates, the model, the scoring](assets/architecture.svg)

**The model is FASHN VTON v1.5**, released January 2026 under Apache-2.0. Two things about it matter here.

It generates in **pixel space** rather than latent space, so garment texture, prints and logos survive without a round trip through a compressor. And it is **maskless by default**: nothing tells it where the shirt may appear. A mask is the usual way to keep a try-on tidy, and it is also why bodies get damaged, because the model has to repaint a fixed region and loses body detail inside it. Without a mask the model has to learn what a person is.

**Every request makes three candidates**, each with its own seed, and picks one by code rather than by eye. Each candidate is scored twice:

| Check | Question it answers |
| --- | --- |
| Body preservation | Did the person change outside the garment? |
| Added detail | Did anything appear that was in neither photo? A necklace, a strap, a logo the shirt does not have |

A candidate that invented something is dropped. Among the clean ones, the highest body score wins. If all three invented something, the best comes back with a flag saying so, never silently.

**Before any of that, two gates run**, and a rejected photo never reaches the model:

| Gate | Model | Refuses |
| --- | --- | --- |
| Person | torchvision Faster R-CNN (COCO) | no person, a product shot, a landscape, a person too small in frame |
| Content | Falconsai/nsfw_image_detection | sexual or explicit images, on both uploads |

Both run on the CPU, so they never take VRAM from the model. A refusal is a normal 422 with a reason you can act on, and the garment category (tops, bottoms, one-piece) is read off the garment photo automatically, so there is nothing to choose.

## The body-preservation score

The person photo is parsed into body parts, the garment region is masked out, and the result is compared with the person photo over every remaining pixel. 100 means those pixels are effectively identical.

| Score | Verdict | Meaning |
| --- | --- | --- |
| 95 to 100 | preserved | untouched pixels are effectively identical |
| 88 to 95 | minor drift | small texture changes outside the garment |
| below 88 | changed | the model rewrote part of the person |

It is pixel similarity, not face recognition. A region the model redraws with slightly different texture dips even when the person looks the same to you. Treat it as a tripwire for "the model started editing the person", not as a face match.

## API

| Method | Path | What it does |
| --- | --- | --- |
| `GET` | `/` | the page |
| `GET` | `/health` | model, device, GPU, the active limits, whether a token is required |
| `GET` | `/categories` | the three categories |
| `POST` | `/tryon` | the try-on |
| `GET` | `/docs` | generated OpenAPI documentation |

`POST /tryon` takes multipart form data: `person` and `garment` files, plus optional `category` (`auto` by default), `garment_photo_type`, `seed`, `num_timesteps` and `guidance_scale`. It returns JSON: the result as base64 PNG, the person photo on the same canvas, the body-preservation score with a per-region breakdown, the added-detail result, and the table of candidates with the one that won.

```bash
curl -s -X POST http://127.0.0.1:8000/tryon \
  -F person=@data/human/person.webp \
  -F garment=@data/garments/shirt.jpg \
  | jq -r '.image' | base64 -d > result.png
```

## For a team

```powershell
python app.py --host 0.0.0.0 --port 8000
```

`0.0.0.0` means "listen on every interface", it is not an address anyone types. Teammates open `http://<your-lan-ip>:8000`; `ipconfig` gives that IP under **IPv4 Address**. Windows asks about the firewall the first time, and the answer is Private networks only. The GPU still runs one try-on at a time and queues the rest, so five people wait rather than crash it.

Before anyone else can reach the port, set a token:

```powershell
$env:TRYON_API_TOKEN = "some long random string"
python app.py --host 0.0.0.0
```

`POST /tryon` then needs `X-API-Token`, and answers 401 without it. The page has a token field that remembers what you type. Leave the variable unset and nothing changes.

For a GPU host that is not your desk, there is a `Dockerfile` on CUDA 12.6 with the weights as a mounted volume:

```bash
docker build -t virtual-tryon .
docker run --gpus all -p 8000:8000 -v "${PWD}/weights:/app/weights" virtual-tryon
```

The image has not been built in this repository, so treat the Dockerfile as reviewed but unproven until the first build on your machine.

## Limitations

- **The model has never run on the GPU this was written for.** It was built and tested on a machine with no GPU: the API, the gates, the scoring and the page are exercised by 47 tests, and the model itself has only been run through FASHN's own hosted demo, not through this code. The first real run is his.
- **Three candidates triple the wait.** One pass is 40 to 90 seconds on a 3060, so a request is roughly two to four minutes. `TRYON_CANDIDATES=1` turns selection off if speed matters more than cleanliness.
- **Collar seams are the known weak spot.** Where the garment meets the neck, the model sometimes leaves a faint line from the old collar. It sits in the seam zone the added-detail check deliberately ignores, because legitimate hard edges live there.
- **The added-detail threshold is tuned on one person and one garment** plus a synthetic case, not a validation set. It separates cleanly on those, but more real pairs would sharpen it.
- **The score is pixel similarity, not identity.** It catches the model editing the person; it does not prove the person is the same human.
- **Output is 576x864**, the model's native canvas. Anything larger is upscaled after the fact.
- **The licence blocks commercial self-hosting**, see below.

## Licences

Read this before building anything commercial on it.

**FASHN VTON v1.5, code and weights: Apache-2.0.** The `LICENSE` file in `fashn-AI/fashn-vton-1.5` is the full Apache-2.0 text, copyright FASHN AI, and the Hugging Face model card for the weights carries the same licence with no separate weights terms. GitHub's sidebar shows "Other" for that repository because its detector fails to match the file, not because the terms differ.

Apache-2.0 means commercial use is allowed, with no fee and no copyleft on your own code. It requires keeping the copyright and licence notices, shipping a copy of the licence, and stating what you changed. It grants a patent licence and no trademark rights. There is no warranty.

**The catch is one dependency, not the model.** `fashn_human_parser` is loaded at start-up and used on every request to build the clothing-agnostic image, so it cannot be skipped. Its own `LICENSE` says the underlying model is a fine-tuned SegFormer and inherits the **NVIDIA Source Code License for SegFormer**, whose section 3.3 reads: the work "only may be used or intended for use non-commercially", where "non-commercially" means "research or evaluation purposes only".

So, plainly:

* research, a portfolio, a personal app, an internal experiment: fine, use it as it is, keep the notices;
* a product you charge for, self-hosted on this stack: not permitted as it stands, because of that parser.

Two ways out, in order of effort:

1. **Use FASHN's hosted API** instead of local weights. Their pricing page lists a commercial use licence with API credits ($0.075 per credit, one credit per image, $7.50 minimum). The model already sits behind one class in `src/tryon/engine.py`, so an API backend is a contained change.
2. **Replace the parser** with one whose licence allows commercial use, for example `sayeed99/segformer_b3_clothes` (MIT), and remap its labels. Real work, and quality is unproven, because the try-on model was trained against the FASHN parser's masks.

Other models, checked 14 December 2026: IDM-VTON's weights are CC BY-NC-SA 4.0, non-commercial. Leffa's own code and weights are MIT, but its demo builds masks with SCHP and DensePose and those terms were not established. CatVTON has no licence file at all, which leaves it all rights reserved by default.

**MIT covers this project's own code only**, as the root `LICENSE` says: the service, the page, the tests and the scripts that live in this repository. The runtime stack it calls keeps its own licences, and none of them is the MIT file at the root: FASHN VTON v1.5 and its weights are Apache-2.0, the FASHN human parser is under the NVIDIA SegFormer licence described above and is research or evaluation only, DWPose and YOLOX are Apache-2.0, the NSFW classifier is Apache-2.0, CLIP is MIT and torchvision is BSD-3-Clause. Shipping this as a product means satisfying every one of those, not only the MIT licence at the root.

## Repository

| Path | What is in it |
| --- | --- |
| `app.py` | entry point, `--host` and `--port` |
| `src/tryon/service.py` | the API, the routes, the refusal path |
| `src/tryon/gates.py` | the person and content checks, and `validate_request` |
| `src/tryon/engine.py` | the FASHN VTON v1.5 wrapper |
| `src/tryon/scoring.py` | body preservation, added detail, candidate selection |
| `src/tryon/static/index.html` | the page |
| `src/tryon/inference.py` | command-line try-on |
| `tests/` | 47 tests, no GPU needed |
| `assets/` | the banner, the diagram, the screenshots, the recording |

```bash
python -m pytest tests -q
```

Configuration is environment variables, all optional: `TRYON_WEIGHTS_DIR`, `TRYON_DEVICE`, `TRYON_GATE_DEVICE`, `TRYON_CANDIDATES`, `TRYON_API_TOKEN`, `TRYON_MAX_UPLOAD_MB`, `TRYON_PERSON_MIN_SCORE`, `TRYON_NSFW_REJECT_AT`, `TRYON_MAX_QUEUE_WAIT_S`.
