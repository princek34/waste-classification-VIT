import io
import json
import logging
import os
import time
import urllib.request
from typing import Any, Dict, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

Image.MAX_IMAGE_PIXELS = 25_000_000

logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO"),
    format="[%(asctime)s] [%(levelname)s] [ml-service]: %(message)s",
)
logger = logging.getLogger("ml-service")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CLASSES = json.load(open(os.path.join(BASE_DIR, "classes.json"), encoding="utf-8"))
N = len(CLASSES)

MAX_UPLOAD_BYTES = int(os.environ.get("MAX_UPLOAD_MB", "5")) * 1024 * 1024
ENABLE_TORCH_FALLBACK = os.environ.get("ENABLE_TORCH_FALLBACK", "true").lower() == "true"
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

DEFAULT_RESNET_URL = (
    "https://github.com/princek34/waste-classification-VIT/releases/download/v1.0/resnet50_best_int8.onnx"
)

MODEL_META = {
    "resnet50": {
        "onnx_candidates": ["resnet50_best_int8.onnx", "resnet50_best.onnx"],
        "pth_file": "resnet50_best.pth",
        "download_url": os.environ.get("RESNET_MODEL_URL", DEFAULT_RESNET_URL).strip() or DEFAULT_RESNET_URL,
        "download_dest": "resnet50_best_int8.onnx",
        "test_accuracy": 0.9599,
        "test_macro_f1": 0.9611,
        "per_class_f1": [0.9779, 0.9568, 0.9661, 0.9436],
    },
    "vit": {
        "onnx_candidates": ["vit_best_int8.onnx", "vit_best.onnx"],
        "pth_file": "vit_best.pth",
        "download_url": os.environ.get("VIT_MODEL_URL", "").strip(),
        "download_dest": "vit_best_int8.onnx",
        "test_accuracy": 0.9518,
        "test_macro_f1": 0.9531,
        "per_class_f1": [0.9755, 0.9415, 0.9631, 0.9321],
    },
}

MODELS: Dict[str, Dict[str, Any]] = {}
LOAD_ERRORS: Dict[str, str] = {}


def _maybe_download(url: str, dest_path: str) -> Optional[str]:
    if not url:
        return None
    if os.path.exists(dest_path) and os.path.getsize(dest_path) > 0:
        return dest_path
    tmp = dest_path + ".part"
    logger.info("Downloading model from %s -> %s", url, dest_path)
    req = urllib.request.Request(url, headers={"User-Agent": "waste-classifier-ml/2.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
    os.replace(tmp, dest_path)
    logger.info("Downloaded %s (%.2f MB)", dest_path, os.path.getsize(dest_path) / (1024 * 1024))
    return dest_path


def _load_onnx(name: str, meta: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    candidates = [os.path.join(BASE_DIR, f) for f in meta["onnx_candidates"]]
    onnx_path = next((p for p in candidates if os.path.exists(p) and os.path.getsize(p) > 0), None)
    if not onnx_path and meta["download_url"]:
        dest = os.path.join(BASE_DIR, meta["download_dest"])
        try:
            onnx_path = _maybe_download(meta["download_url"], dest)
        except Exception as exc:
            LOAD_ERRORS[name] = f"download_failed: {exc}"
            logger.error("Failed downloading %s ONNX model: %s", name, exc)
            return None
    if not onnx_path:
        return None
    try:
        from onnx_runner import OnnxModelWrapper

        runner = OnnxModelWrapper(onnx_path, IMAGENET_MEAN, IMAGENET_STD, image_size=224)
        logger.info("Loaded %s via ONNX Runtime (%s, %.2f MB)", name, os.path.basename(onnx_path), runner.model_size_mb)
        return {
            "runtime": "onnxruntime",
            "runner": runner,
            "model_size_mb": runner.model_size_mb,
            **meta,
        }
    except Exception as exc:
        LOAD_ERRORS[name] = f"load_failed: {exc}"
        logger.warning("Could not load ONNX model %s: %s", name, exc)
        return None


def _load_pytorch(name: str, meta: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if not ENABLE_TORCH_FALLBACK:
        return None
    pth_path = os.path.join(BASE_DIR, meta["pth_file"])
    if not os.path.exists(pth_path):
        return None
    try:
        import torch
        import torch.nn as nn
        from torchvision import models, transforms

        device = "cpu"
        if name == "resnet50":
            net = models.resnet50()
            net.fc = nn.Linear(net.fc.in_features, N)
        else:
            import timm

            net = timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=N)

        net.load_state_dict(torch.load(pth_path, map_location=device, weights_only=True))
        net.to(device).eval()

        pre = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )
        size_mb = round(os.path.getsize(pth_path) / (1024 * 1024), 2)
        logger.info("Loaded %s via PyTorch (%s, %.2f MB)", name, meta["pth_file"], size_mb)
        return {
            "runtime": "pytorch",
            "net": net,
            "pre": pre,
            "torch": torch,
            "model_size_mb": size_mb,
            **meta,
        }
    except Exception as exc:
        logger.warning("Could not load PyTorch model %s: %s", name, exc)
        return None


def load_models():
    for name, meta in MODEL_META.items():
        loaded = _load_onnx(name, meta) or _load_pytorch(name, meta)
        if loaded:
            MODELS[name] = loaded
        else:
            logger.info("Model '%s' not loaded (weights not provided).", name)
    if not MODELS:
        logger.warning("No models loaded! Place ONNX/PTH weights in ml-service/ or set RESNET_MODEL_URL/VIT_MODEL_URL.")


load_models()

raw_origins = os.environ.get("ALLOWED_ORIGINS", "*").strip()
allowed_origins = ["*"] if raw_origins == "*" else [o.strip() for o in raw_origins.split(",") if o.strip()]

app = FastAPI(title="Waste Classifier ML Service", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


STATIC_DIR = os.path.join(BASE_DIR, "static")
if os.path.isdir(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def root():
    index_path = os.path.join(STATIC_DIR, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {
        "service": "waste-classifier-ml-service",
        "status": "ok",
        "models": list(MODELS.keys()),
        "runtimes": {k: v["runtime"] for k, v in MODELS.items()},
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "models": list(MODELS.keys()),
        "runtimes": {k: v["runtime"] for k, v in MODELS.items()},
        "classes": CLASSES,
        "load_errors": LOAD_ERRORS,
    }


@app.get("/benchmark")
def benchmark():
    return {
        "test_split_size": 1473,
        "classes": CLASSES,
        "models": {
            k: {
                "test_accuracy": v["test_accuracy"],
                "test_macro_f1": v["test_macro_f1"],
                "per_class_f1": v["per_class_f1"],
                "loaded": k in MODELS,
            }
            for k, v in MODEL_META.items()
        },
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not MODELS:
        raise HTTPException(status_code=503, detail="No ML models are loaded on this server.")

    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail=f"Expected image upload, got {file.content_type}.")

    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds maximum allowed size (5 MB).")

    try:
        img = Image.open(io.BytesIO(data)).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}")

    results = []
    for name, m in MODELS.items():
        if m["runtime"] == "onnxruntime":
            probs, latency_ms = m["runner"].predict_probs(img)
            probs_list = [float(p) for p in probs]
        else:
            torch = m["torch"]
            x = m["pre"](img).unsqueeze(0)
            t0 = time.perf_counter()
            with torch.no_grad():
                probs = torch.softmax(m["net"](x), dim=1)[0]
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            probs_list = [float(p) for p in probs]

        idx = max(range(len(probs_list)), key=lambda i: probs_list[i])
        results.append(
            {
                "model": name,
                "label": CLASSES[idx],
                "confidence": probs_list[idx],
                "probabilities": {c: p for c, p in zip(CLASSES, probs_list)},
                "latency_ms": latency_ms,
                "runtime": m["runtime"],
                "test_accuracy": m["test_accuracy"],
                "test_macro_f1": m["test_macro_f1"],
            }
        )

    agree = (results[0]["label"] == results[1]["label"]) if len(results) >= 2 else True
    return {
        "results": results,
        "agree": agree,
        "single_model": len(results) == 1,
        "models_used": [r["model"] for r in results],
    }
