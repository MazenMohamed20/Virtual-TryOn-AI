# Virtual try-on in a container, for a machine with an NVIDIA GPU.
#
#   docker build -t virtual-tryon .
#   docker run --gpus all -p 8000:8000 -v "${PWD}/weights:/app/weights" virtual-tryon
#
# The weights are a volume, not baked into the image: 2.3 GB that should not be
# rebuilt every time the code changes. Download them once with
#   python scripts/download_weights.py --weights-dir ./weights
# on any machine, then mount that folder.
#
# The gate models (~1 GB) and the human parser (244 MB) download themselves on
# the first request, into the Hugging Face cache inside the container. Mount
# /root/.cache/huggingface if you want them to survive a container rebuild.

FROM nvidia/cuda:12.6.3-cudnn-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TRYON_WEIGHTS_DIR=/app/weights

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 \
        python3-pip \
        git \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# The CUDA build of torch has to come from PyTorch's index; the plain PyPI
# wheel is CPU-only on some platforms and silently slow here.
RUN pip3 install --break-system-packages --no-cache-dir \
        --index-url https://download.pytorch.org/whl/cu126 \
        torch==2.14.1 torchvision==0.29.1

COPY requirements.txt ./
RUN pip3 install --break-system-packages --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python3 -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"

CMD ["python3", "app.py", "--host", "0.0.0.0", "--port", "8000"]
