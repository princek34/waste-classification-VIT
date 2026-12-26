FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=1 \
    ENABLE_TORCH_FALLBACK=false \
    PORT=10000

WORKDIR /app

COPY requirements-api.txt .
RUN pip install --root-user-action=ignore --upgrade pip && \
    pip install --root-user-action=ignore -r requirements-api.txt

COPY classes.json ensemble.py main.py onnx_runner.py ./
COPY static/ ./static/

# Optional build-time download & SHA-256 verification for ResNet-50 and ViT INT8 ONNX models
ARG RESNET_MODEL_URL="https://github.com/princek34/waste-classification-VIT/releases/download/v1.0/resnet50_best_int8.onnx"
ARG RESNET_MODEL_SHA256=""
ARG VIT_MODEL_URL=""
ARG VIT_MODEL_SHA256=""

RUN RESNET_URL="$RESNET_MODEL_URL" RESNET_SHA="$RESNET_MODEL_SHA256" \
    VIT_URL="$VIT_MODEL_URL" VIT_SHA="$VIT_MODEL_SHA256" \
    python -c "import hashlib, os, urllib.request
def fetch(url, dest, sha):
    if not url:
        return
    req = urllib.request.Request(url, headers={'User-Agent': 'docker-build'})
    data = urllib.request.urlopen(req, timeout=180).read()
    if sha:
        actual = hashlib.sha256(data).hexdigest().lower()
        assert actual == sha.lower(), f'SHA-256 mismatch for {dest}: {actual} != {sha}'
    with open(dest, 'wb') as f:
        f.write(data)
    print(f'Downloaded {dest} ({len(data)/1048576:.2f} MB)')
fetch(os.environ.get('RESNET_URL', ''), '/app/resnet50_best_int8.onnx', os.environ.get('RESNET_SHA', ''))
fetch(os.environ.get('VIT_URL', ''), '/app/vit_best_int8.onnx', os.environ.get('VIT_SHA', ''))"

RUN useradd --create-home appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 10000

CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-10000} --workers 1"]
