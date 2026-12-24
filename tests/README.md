# Tests

48 tests over the service layer: the HTTP contract, the gates every request
passes through, the image helpers and the body-preservation score. The model
itself is faked (see `conftest.py`), so the suite needs no GPU, no weights and
no network, and runs in about six seconds.

```bash
pip install fastapi==0.162.5 python-multipart==0.0.32 Pillow==12.3.0 numpy==2.2.6 pytest==9.2.0 httpx==0.29.0
python -m pytest tests -q
```

`.github/workflows/tests.yml` runs the same command on every push and pull
request.

## What each file covers

| File | What it pins |
| --- | --- |
| `test_api.py` (21) | The HTTP contract: status codes and error bodies for a bad upload, a rejected image and an oversized request, what `/health` reports, and that a request refused by a gate never reaches the model. |
| `test_gates.py` (10) | The gates: no person found, a person too small in frame, an NSFW score over the limit, a garment that is not a top. Each one must reject with its own code and reason. |
| `test_image_utils.py` (7) | Upload decoding: garbage and empty uploads are refused with the right error, EXIF-rotated photos come out upright, large images are scaled down, and the letterbox keeps proportions without cropping. |
| `test_scoring.py` (10) | The body-preservation score: identical labels score full marks, and clothing that covers the person's labels lowers the score in the expected direction. |

## What a red run means

A red run means the service contract or a rule broke, not that the model got
worse:

- a request that should be refused is now accepted, or refused with the wrong
  code, which is the one that matters for a try-on service (an image with no
  person, or an NSFW image, reaching the model),
- `/health` stopped reporting something the deployment depends on,
- the image helpers started cropping, rotating wrongly, or accepting junk,
- the score stopped reacting to coverage.

The model is never loaded here. A red run is never "the try-on output looks
different". Fix the code or change the test on purpose; do not merge a red run
to clear it.
