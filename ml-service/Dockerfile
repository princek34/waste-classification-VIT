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

# Optional build-time download of quantized ONNX models
ARG RESNET_MODEL_URL=""
ARG VIT_MODEL_URL=""
RUN if [ -n "$RESNET_MODEL_URL" ]; then \
      python -c "import urllib.request; urllib.request.urlretrieve('$RESNET_MODEL_URL', '/app/resnet50_best_int8.onnx')"; \
    fi && \
    if [ -n "$VIT_MODEL_URL" ]; then \
      python -c "import urllib.request; urllib.request.urlretrieve('$VIT_MODEL_URL', '/app/vit_best_int8.onnx')"; \
    fi

RUN useradd --create-home appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 10000

CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-10000} --workers 1"]
