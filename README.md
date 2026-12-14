# Virtual Try-On

Put a garment on a person and leave the person alone. You upload a photo of a
person and a photo of a garment; the service returns the same person wearing
that garment, at the same pose, with the same face, hands and body. It runs
locally on one consumer GPU, behind a FastAPI service, with a small web page in
front of it.

The repository started as an IDM-VTON skeleton that never produced an image.
The model is now FASHN VTON v1.5, the pipeline is wired end to end, and every
result comes back with a measured body-preservation score.

## What it does

1. You send two photos to `POST /tryon`, or drop them on the page at `/`.
2. Two checks run before anything else: is there really a person in the photo,
   and is the content acceptable. A rejected photo never reaches the model.
3. The person photo is fitted onto the model canvas without distortion.
4. FASHN VTON v1.5 generates three candidates, each with its own seed.
5. Every candidate is scored twice: how much of the person survived, and
   whether anything appeared that was in neither photo. Code picks the winner,
   never a person looking at thumbnails.

## Why this model

FASHN VTON v1.5, released January 2026 under Apache-2.0.

It generates in pixel space instead of latent space, which keeps garment
texture, logos and patterns sharp, and it is **maskless by default**: there is
no segmentation mask telling it where the shirt may appear. That design choice
is the reason it fits this project. A mask forces the model to repaint a fixed
region and leaves everything else alone, but it also erases body-specific
detail inside that region and stops a loose garment from taking its natural
shape. Without a mask, the model has to learn which parts of a person should
not change.

The numbers: 972M parameters, MMDiT, 576x864 output, bf16 on Ampere and newer
(an RTX 3060 qualifies), about 2 GB of weights, and the pipeline brings DWPose
for pose keypoints plus FASHN's human parser for body labels.

What the repo used to target, IDM-VTON (2024), is the older generation: latent
space, mask-based, and it needs DensePose and a body model on top. FitDiT and
Leffa both score well on the published fidelity benchmarks, but they are
mask-based as well, and the thing being asked for here is precisely the part a
mask makes hard.

This is a design argument, not a benchmark I ran. No try-on model has been
compared on your photos in this repo. If you want that comparison, run
`python -m tryon.inference` with the same two photos on each model and compare
the scores and the images.

## How a request flows

```
upload -> decode and validate -> gates -> letterbox to 576x864 -> model -> score -> JSON
```

The gates are the part that keeps the model honest:

| Check | Model | What it refuses |
| --- | --- | --- |
| Person | torchvision Faster R-CNN (MobileNetV3, COCO) | no person, a product shot, a landscape, a person too small in the frame |
| Content | Falconsai/nsfw_image_detection (ViT) | sexual or explicit images, on both uploads |
| Category | CLIP ViT-B/32 zero-shot | nothing: it reads tops / bottoms / one-pieces off the garment photo |

All three run on the CPU by default (`TRYON_GATE_DEVICE`), so they never take
VRAM away from the try-on model. They are small, they download once, and they
need no API key and no network after the first run.

Every rule lives in one function, `validate_request` in `src/tryon/gates.py`.
The API and the command line both call it, and nothing else calls the model.

A refusal is a normal 422 with a reason you can act on:

```json
{
  "error": {
    "code": "no_person",
    "message": "No person was found in the person photo, so there is nothing to dress.",
    "hint": "Use a photo of a person standing or sitting, showing at least the upper body. Product shots, landscapes and objects are refused.",
    "details": { "person_score": 0.11, "reason": "no person detected (best person score 0.11)" }
  }
}
```

## Best of three, chosen by code

One pass of a diffusion model can invent a detail. A necklace that was not
there, a strap, a logo the shirt does not have. Asking the model not to is not
an option here: FASHN VTON v1.5 takes no text prompt at all, so there is no
negative prompt to give it. Its own release notes say it "needs no prompts,
just images", and the pipeline's call signature confirms it: person image,
garment image, category, photo type, sample count, steps, guidance, seed,
segmentation-free. No prompt anywhere.

So the answer is selection instead of instruction. Each request generates
`TRYON_CANDIDATES` candidates (3 by default), one seed each, and both checks
run on every one:

* body preservation, below;
* **added detail**: inside the area the model rewrote, and away from the seams
  where the garment meets skin or hair, it looks for pixels that stand out from
  their own small neighbourhood. A thin bright structure on a smooth shirt is
  exactly what that finds. The result is a ratio, an allowance raised by the
  garment photo's own thin detail (so a print is not accused of inventing its
  own print), and a 0-100 score.

A candidate that added something is out. Among the clean ones the highest body
score wins. If every candidate in the batch added something, the best of them
comes back anyway with `all_candidates_flagged: true` and the full table, never
silently.

The threshold is tuned on real output, not guessed: on the same person and
garment, the candidate with the invented necklace measures 0.0014 of the
rewritten area, a clean FASHN candidate 0.00009, an IDM-VTON run 0.00002, and a
synthetic thin line drawn across a shirt 0.0149. The threshold sits in the gap
at 0.0005. That is one pair and one synthetic case, not a validation set, so
treat the number as a starting point you can move with `added_detail`'s
arguments.

Cost: three passes instead of one, so roughly three times the generation time
per request. Memory is flat, because the candidates run one after another.

## The body-preservation score

Asking a diffusion model not to change the body is not the same as proving it
did not. So every result is measured.

The person photo is parsed into body parts (face, hair, arms, hands, legs,
torso, background), the garment region for the chosen category is masked out
and dilated by 10 px, and the person photo is compared with the result over
every remaining pixel using SSIM. The API returns the overall number, a
per-region breakdown, and the coverage of each region, so a region that is not
in frame is reported as unscored instead of being counted as a perfect 100.

| Score | Verdict | Meaning |
| --- | --- | --- |
| 95 to 100 | preserved | untouched pixels are effectively identical |
| 88 to 95 | minor drift | small texture changes outside the garment |
| below 88 | changed | the model rewrote part of the person |

The number is pixel similarity, not identity recognition. A region the model
redraws with a slightly different texture will dip even when the person looks
the same to you, and a face turned away from the camera carries less signal
than a face looking at it. Treat it as a tripwire for "the model started
editing the person", not as a face match.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# weights: about 2 GB, plus ~244 MB for the human parser on first use
python scripts/download_weights.py --weights-dir ./weights

# one try-on from the command line, no server
python -m tryon.inference \
  --person data/human/person.webp \
  --garment data/garments/shirt.jpg \
  --out out.png

# or the service and the page
python app.py
# open http://127.0.0.1:8000
```

`scripts/download_weights.py` pulls the model and the two DWPose files from
Hugging Face into `./weights`. The human parser downloads itself on the first
request and lands in the Hugging Face cache.

Configuration is environment variables, all optional:

| Variable | Default | Meaning |
| --- | --- | --- |
| `TRYON_WEIGHTS_DIR` | `weights` | where the model weights live |
| `TRYON_DEVICE` | `auto` | `cuda`, `cpu`, or `auto` |
| `TRYON_GATE_DEVICE` | `cpu` | device for the three gate models |
| `TRYON_MAX_UPLOAD_MB` | `20` | upload size limit |
| `TRYON_PERSON_MIN_SCORE` | `0.60` | person-detection confidence floor |
| `TRYON_PERSON_MIN_HEIGHT_RATIO` | `0.25` | person must fill this share of the frame height |
| `TRYON_NSFW_REJECT_AT` | `0.60` | content-check rejection threshold |
| `TRYON_MAX_QUEUE_WAIT_S` | `120` | how long a second request waits for the GPU |
| `TRYON_CANDIDATES` | `3` | candidates generated per request; the winner is picked by code |
| `TRYON_API_TOKEN` | unset | when set, `POST /tryon` requires it in the `X-API-Token` header |

## Running it for a team

Three things, in the order you need them: put it on the network, put a lock on
it, and get it off your desk later if you want.

### On your local network

```powershell
python app.py --host 0.0.0.0 --port 8000
```

`0.0.0.0` means "listen on every interface", it is not an address anyone types.
Teammates open `http://<your-lan-ip>:8000`. To find that IP on Windows:

```powershell
ipconfig
```

and read the **IPv4 Address** of the adapter that is actually connected
(something like `192.168.1.23`). Windows will pop a firewall prompt the first
time the app listens; allow it on **Private networks** only. If the prompt was
dismissed by accident, the rule can be added later with
`New-NetFirewallRule -DisplayName "Virtual Try-On" -Direction Inbound -LocalPort 8000 -Protocol TCP -Action Allow`.

On macOS or Linux the same flag works; `ipconfig getifaddr en0` or `hostname -I`
gives the address.

The GPU is still the limit: the service runs one try-on at a time and queues
the rest, so a team of five does not crash it, it just waits.

### A shared secret

Set a token before anyone else can reach the port:

```powershell
$env:TRYON_API_TOKEN = "some long random string"
python app.py --host 0.0.0.0
```

Now `POST /tryon` needs the token in an `X-API-Token` header, and answers 401
without it:

```bash
curl -s -X POST http://192.168.1.23:8000/tryon \
  -H "X-API-Token: some long random string" \
  -F person=@person.jpg -F garment=@shirt.jpg \
  | jq -r '.image' | base64 -d > result.png
```

The page has a token field next to the button, remembers it in the browser, and
sends the same header. `/health` and `/` stay open on purpose: you need the page
to load before you can type a token, and `/health` only reports the device and
the limits. Leave `TRYON_API_TOKEN` unset and nothing changes, which is what you
want on your own machine.

### In a container

For a GPU host that is not your desk. The `Dockerfile` is on CUDA 12.6 with the
matching torch wheels, and the weights are a mounted volume rather than baked
into the image:

```bash
docker build -t virtual-tryon .
docker run --gpus all -p 8000:8000 \
  -v "${PWD}/weights:/app/weights" \
  -e TRYON_API_TOKEN="some long random string" \
  virtual-tryon
```

The host needs the NVIDIA driver and `nvidia-container-toolkit` for `--gpus all`
to work; without them the container starts and the try-on falls back to the CPU,
which is unusably slow but not a crash. The gate models and the human parser
download into the container's Hugging Face cache on first request, so mount
`/root/.cache/huggingface` as well if you want them to survive a rebuild. The
image itself has not been built in this repository, so treat the Dockerfile as
reviewed but unproven until the first `docker build` on your machine.

## API

| Method | Path | What it does |
| --- | --- | --- |
| `GET` | `/` | the web page: drop both photos, before/after slider, score |
| `GET` | `/health` | model, device, GPU name and VRAM, the active limits |
| `GET` | `/categories` | the three categories and whether auto-detect is on |
| `POST` | `/tryon` | the try-on itself |
| `GET` | `/docs` | generated OpenAPI documentation |

`POST /tryon` takes multipart form data:

| Field | Type | Default |
| --- | --- | --- |
| `person` | file | required |
| `garment` | file | required |
| `category` | `tops`, `bottoms`, `one-pieces`, `auto` | `auto` |
| `garment_photo_type` | `model`, `flat-lay`, `auto` | `auto` |
| `seed` | int | `42` |
| `num_timesteps` | int, 20 fast / 30 balanced / 50 quality | `30` |
| `guidance_scale` | float | `1.5` |

It returns JSON. The image is base64 PNG, and `person` is the person photo on
the same canvas, so the two can be compared or slid between directly.

```bash
curl -s -X POST http://127.0.0.1:8000/tryon \
  -F person=@data/human/person.webp \
  -F garment=@data/garments/shirt.jpg \
  -F category=auto \
  | jq -r '.image' | base64 -d > result.png
```

```json
{
  "image": "iVBORw0KGgo...",
  "person": "iVBORw0KGgo...",
  "mime": "image/png",
  "size": { "width": 576, "height": 864 },
  "category": "tops",
  "category_confidence": 0.93,
  "category_scores": { "tops": 0.93, "bottoms": 0.05, "one-pieces": 0.02 },
  "garment_photo_type": "flat-lay",
  "added_detail": {
    "score": 100.0,
    "flagged": false,
    "anomaly_ratio": 0.00009,
    "allowance": 0.0005,
    "region_coverage": 0.24,
    "scored": true,
    "method": "share of the rewritten area whose pixels stand out from their own 7x7 neighbourhood..."
  },
  "candidates": [
    { "index": 0, "seed": 42, "body_score": 97.4, "added_detail_score": 12.0, "added_detail_flagged": true, "anomaly_ratio": 0.0014, "seconds": 6.1 },
    { "index": 1, "seed": 43, "body_score": 96.8, "added_detail_score": 100.0, "added_detail_flagged": false, "anomaly_ratio": 0.00009, "seconds": 6.0 },
    { "index": 2, "seed": 44, "body_score": 97.1, "added_detail_score": 100.0, "added_detail_flagged": false, "anomaly_ratio": 0.00004, "seconds": 6.2 }
  ],
  "chosen": 1,
  "checked_candidates": 3,
  "all_candidates_flagged": false,
  "body_preservation": {
    "score": 97.4,
    "verdict": "preserved",
    "method": "SSIM between the person photo and the result over every pixel outside the garment region (human parsing labels, garment area dilated 10 px)",
    "regions": {
      "face_and_hair": { "score": 98.1, "coverage": 0.11, "scored": true },
      "hands": { "score": 96.8, "coverage": 0.01, "scored": true },
      "arms": { "score": 97.9, "coverage": 0.06, "scored": true },
      "legs_and_feet": { "score": 99.0, "coverage": 0.14, "scored": true },
      "background": { "score": 96.2, "coverage": 0.33, "scored": true }
    },
    "garment_coverage": 0.35
  },
  "device": "cuda",
  "dtype": "bfloat16",
  "vram_peak_mb": 6400.0,
  "timings_ms": { "decode": 41.0, "person_gate": 120.0, "inference": 5400.0, "scoring": 380.0 }
}
```

The numbers above show the shape of the response, not a measurement from this
repository. The service reports the real ones per request.

## Speed and memory on a 12 GB card

The model weights are about 2 GB in bf16 and the canvas is 576x864, so the
weight footprint leaves most of a 3060 free; the peaks come from attention
activations at that resolution and from classifier-free guidance, which runs
two passes per step. `vram_peak_mb` in the response is the honest number for
your machine, measured with `torch.cuda.max_memory_allocated()`. The three
gate models are pinned to the CPU by default so they do not compete for VRAM.

One request runs at a time. The GPU is guarded by a lock, and a second caller
waits up to `TRYON_MAX_QUEUE_WAIT_S` before getting a 503.

## Tests

```bash
python -m pytest tests -q
```

The tests do not need a GPU and do not download anything. They use a stub
engine and fake gates to check the HTTP contract, the order the gates run in,
that a refused image never reaches the model, the score's behaviour on
identical, garment-only and face-edited images, and the upload validation.

## Layout

| Path | What is in it |
| --- | --- |
| `app.py` | entry point, puts `src/` on the path and runs the app |
| `src/tryon/service.py` | FastAPI app, routes, error handling |
| `src/tryon/gates.py` | the person, content and category checks, and `validate_request` |
| `src/tryon/engine.py` | the FASHN VTON v1.5 wrapper |
| `src/tryon/scoring.py` | the body-preservation score |
| `src/tryon/image_utils.py` | loading, validation, canvas geometry, base64 |
| `src/tryon/config.py` | settings from environment variables |
| `src/tryon/static/index.html` | the page |
| `src/tryon/inference.py` | command-line try-on |
| `tests/` | pytest suite, no GPU needed |
| `data/human/person.webp`, `data/garments/shirt.jpg` | sample inputs |

## Limits

- Output is 576x864, the model's native canvas. Anything larger is upscaled
  after the fact, not generated at that size.
- The score measures pixel similarity on the untouched pixels. It is a
  tripwire, not a face-identity check.
- The gates are small models with real failure modes: a person seen from
  behind, a heavy occluder, or a very unusual crop can fail the person check,
  and the CLIP category guess is a guess. Every gate has an override: pass
  `category` explicitly, and the thresholds are environment variables.
- One GPU, one request at a time. There is no batching and no job queue that
  survives a restart.
- Nothing is stored. Uploads are processed in memory and discarded, and no
  image is written to disk by the service.
- `mpips_smplify_public_v2/` and `src/tryon/checkpoint_check.py` are left from
  the IDM-VTON plan and are not used by the service. `checkpoint_check.py`
  checks for IDM-VTON checkpoint files that this pipeline never reads.
- The human parser weights ship under FASHN's own licence, not Apache-2.0.
  Read it before commercial use.

## Licences

Read this before you build anything commercial on it.

**FASHN VTON v1.5** (code and weights): Apache-2.0. The `LICENSE` file in
`fashn-AI/fashn-vton-1.5` is the full Apache-2.0 text, copyright FASHN AI, and
the Hugging Face model card for the weights carries the same licence with no
separate weights terms. GitHub's sidebar shows "Other" for that repository
because its detector fails to match the file, not because the terms differ.

Apache-2.0 means: commercial use is allowed, there is no fee and no copyleft on
your own code, and you must keep the copyright and licence notices, ship a copy
of the licence, and state what you changed. It also grants a patent licence and
grants no trademark rights. There is no warranty.

**The catch is one dependency, not the model.** `fashn_human_parser` is loaded
by the pipeline at start-up and used on every request to build the
clothing-agnostic image, so it cannot be skipped. Its own `LICENSE` says the
underlying model is a fine-tuned SegFormer and inherits the **NVIDIA Source
Code License for SegFormer**, whose section 3.3 reads: the work "only may be
used or intended for use non-commercially", where "non-commercially" means
"research or evaluation purposes only".

So, plainly:

* research, a portfolio, a personal app, an internal experiment: fine, use it
  as it is, keep the notices;
* a product you charge for, self-hosted on this stack: not permitted as it
  stands, because of that parser.

The two clean ways out, in order of effort:

1. **Use FASHN's hosted API** instead of local weights. Their pricing page lists
   a commercial use licence with API credits ($0.075 per credit, one credit per
   image, $7.50 minimum). The service keeps the model behind one class in
   `src/tryon/engine.py`, so an API backend is a contained change.
2. **Replace the parser** with one whose licence allows commercial use, for
   example `sayeed99/segformer_b3_clothes` (MIT), and remap its labels. Real
   work, and quality is unproven: the try-on model was trained against the
   FASHN parser's masks.

Other models, for comparison, as checked on 14 December 2026: IDM-VTON's
weights are CC BY-NC-SA 4.0, non-commercial. Leffa's own code and weights are
MIT, but its demo builds masks with SCHP and DensePose and I did not establish
those terms. CatVTON's repository has no licence file at all, which leaves it
all rights reserved by default. None of them is a cleaner commercial choice
than FASHN v1.5, and none of them matches it on body preservation.

Everything else in this repo is MIT, as the root `LICENSE` says. The other
third-party pieces: DWPose and YOLOX are Apache-2.0, the NSFW classifier
(Falconsai) is Apache-2.0, CLIP is MIT, torchvision is BSD-3-Clause.
