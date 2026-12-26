FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=1 \
    ENABLE_TORCH_FALLBACK=false \
    ENABLE_TTA=true \
    PORT=10000

WORKDIR /app

COPY requirements-api.txt .
RUN pip install --root-user-action=ignore --upgrade pip && \
    pip install --root-user-action=ignore -r requirements-api.txt

COPY classes.json download_models.py ensemble.py main.py onnx_runner.py ./
COPY static/ ./static/

# Prefer exact FP32 ONNX (zero quantization accuracy drop); auto-fallback to INT8 if FP32 absent
ARG RESNET_FP32_URL="https://github.com/princek34/waste-classification-VIT/releases/download/v1.0/resnet50_best.onnx"
ARG RESNET_FP32_SHA256=""
ARG RESNET_MODEL_URL="https://github.com/princek34/waste-classification-VIT/releases/download/v1.0/resnet50_best_int8.onnx"
ARG RESNET_MODEL_SHA256=""
ARG VIT_FP32_URL=""
ARG VIT_FP32_SHA256=""
ARG VIT_MODEL_URL=""
ARG VIT_MODEL_SHA256=""

RUN RESNET_FP32_URL="$RESNET_FP32_URL" \
    RESNET_FP32_SHA256="$RESNET_FP32_SHA256" \
    RESNET_MODEL_URL="$RESNET_MODEL_URL" \
    RESNET_MODEL_SHA256="$RESNET_MODEL_SHA256" \
    VIT_FP32_URL="$VIT_FP32_URL" \
    VIT_FP32_SHA256="$VIT_FP32_SHA256" \
    VIT_MODEL_URL="$VIT_MODEL_URL" \
    VIT_MODEL_SHA256="$VIT_MODEL_SHA256" \
    python download_models.py

RUN useradd --create-home appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 10000

CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-10000} --workers 1"]
