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

COPY classes.json main.py onnx_runner.py ./
COPY static/ ./static/

# Pre-download quantized ResNet-50 ONNX (22.6 MB) into the image for instant startup
ARG RESNET_MODEL_URL="https://github.com/princek34/waste-classification-VIT/releases/download/v1.0/resnet50_best_int8.onnx"
ARG VIT_MODEL_URL=""
RUN if [ -n "$RESNET_MODEL_URL" ]; then \
      python -c "import urllib.request; req=urllib.request.Request('$RESNET_MODEL_URL', headers={'User-Agent':'docker-build'}); open('/app/resnet50_best_int8.onnx','wb').write(urllib.request.urlopen(req, timeout=120).read())"; \
    fi && \
    if [ -n "$VIT_MODEL_URL" ]; then \
      python -c "import urllib.request; req=urllib.request.Request('$VIT_MODEL_URL', headers={'User-Agent':'docker-build'}); open('/app/vit_best_int8.onnx','wb').write(urllib.request.urlopen(req, timeout=120).read())"; \
    fi

RUN useradd --create-home appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 10000

CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-10000} --workers 1"]
