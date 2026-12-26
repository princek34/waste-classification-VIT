import hashlib
import io
import json
import logging
import os
import time
import urllib.request
from typing import Any, Dict, Optional

import anyio
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from ensemble import compute_ensemble, preprocess_pil_image, softmax

Image.MAX_IMAGE_PIXELS = 25_000_000

logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO"),
    format="[%(asctime)s] [%(levelname)s] [ml-service]: %(message)s",
)
logger = logging.getLogger("ml-service")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(BASE_DIR, "classes.json"), encoding="utf-8") as f:
    CLASSES = json.load(f)
N = len(CLASSES)

MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", "5"))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
ENABLE_TORCH_FALLBACK = os.environ.get("ENABLE_TORCH_FALLBACK", "true").lower() == "true"
ENABLE_WARMUP = os.environ.get("ENABLE_WARMUP", "false").lower() == "true"
ENABLE_TTA = os.environ.get("ENABLE_TTA", "true").lower() == "true"
FRONTEND_URL = os.environ.get("FRONTEND_URL", "").strip().rstrip("/")
ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP", "BMP", "GIF"}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

DEFAULT_RESNET_FP32_URL = (
    "https://github.com/princek34/waste-classification-VIT/releases/download/v1.0/resnet50_best.onnx"
)
DEFAULT_RESNET_URL = (
    "https://github.com/princek34/waste-classification-VIT/releases/download/v1.0/resnet50_best_int8.onnx"
)


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, str(default)))
    except ValueError:
        return default


MODEL_META: Dict[str, Dict[str, Any]] = {
    "resnet50": {
        "display_name": "ResNet50",
        "architecture": "CNN (torchvision ResNet50, 224x224)",
        # Prefer exact FP32 ONNX first so prediction accuracy is never degraded by quantization
        "onnx_candidates": ["resnet50_best.onnx", "resnet50_best_int8.onnx"],
        "pth_file": "resnet50_best.pth",
        "download_url": os.environ.get("RESNET_FP32_URL", DEFAULT_RESNET_FP32_URL).strip() or os.environ.get("RESNET_MODEL_URL", DEFAULT_RESNET_URL).strip(),
        "download_fallback_url": os.environ.get("RESNET_MODEL_URL", DEFAULT_RESNET_URL).strip(),
        "download_sha256": os.environ.get("RESNET_FP32_SHA256", os.environ.get("RESNET_MODEL_SHA256", "")).strip().lower(),
        "download_dest": "resnet50_best.onnx",
        "download_fallback_dest": "resnet50_best_int8.onnx",
        "ensemble_weight": _env_float("RESNET_WEIGHT", 0.9611),
        "temperature": _env_float("RESNET_TEMP", 1.0),
        "test_accuracy": 0.9599,
        "test_macro_f1": 0.9611,
        "per_class_f1": [0.9779, 0.9568, 0.9661, 0.9436],
    },
    "vit": {
        "display_name": "ViT-B/16",
        "architecture": "Transformer (timm vit_base_patch16_224, 224x224)",
        "onnx_candidates": ["vit_best.onnx", "vit_best_int8.onnx"],
        "pth_file": "vit_best.pth",
        "download_url": os.environ.get("VIT_FP32_URL", "").strip() or os.environ.get("VIT_MODEL_URL", "").strip(),
        "download_fallback_url": os.environ.get("VIT_MODEL_URL", "").strip(),
        "download_sha256": os.environ.get("VIT_FP32_SHA256", os.environ.get("VIT_MODEL_SHA256", "")).strip().lower(),
        "download_dest": "vit_best.onnx",
        "download_fallback_dest": "vit_best_int8.onnx",
        "ensemble_weight": _env_float("VIT_WEIGHT", 0.9531),
        "temperature": _env_float("VIT_TEMP", 1.0),
        "test_accuracy": 0.9518,
        "test_macro_f1": 0.9531,
        "per_class_f1": [0.9755, 0.9415, 0.9631, 0.9321],
    },
}

MODELS: Dict[str, Dict[str, Any]] = {}
LOAD_ERRORS: Dict[str, str] = {}


def _verify_sha256(path: str, expected: str) -> None:
    if not expected:
        return
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    actual = h.hexdigest().lower()
    if actual != expected:
        os.remove(path)
        raise ValueError(f"SHA-256 mismatch for {os.path.basename(path)}: expected {expected}, got {actual}")


def _maybe_download(url: str, dest_path: str, expected_sha256: str = "") -> Optional[str]:
    if not url:
        return None
    if not (url.startswith("https://") or url.startswith("http://")):
        raise ValueError(f"Unsupported model URL scheme: {url}")
    if os.path.exists(dest_path) and os.path.getsize(dest_path) > 0:
        return dest_path
    tmp = dest_path + ".part"
    logger.info("Downloading model from %s -> %s", url, dest_path)
    req = urllib.request.Request(url, headers={"User-Agent": "waste-classifier-ml/2.1"})
    with urllib.request.urlopen(req, timeout=180) as resp, open(tmp, "wb") as out:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
    if expected_sha256:
        _verify_sha256(tmp, expected_sha256)
    os.replace(tmp, dest_path)
    logger.info("Downloaded %s (%.2f MB)", dest_path, os.path.getsize(dest_path) / (1024 * 1024))
    return dest_path


def _load_onnx(name: str, meta: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    candidates = [os.path.join(BASE_DIR, f) for f in meta["onnx_candidates"]]
    onnx_path = next((p for p in candidates if os.path.exists(p) and os.path.getsize(p) > 0), None)
    if not onnx_path and meta["download_url"]:
        dest = os.path.join(BASE_DIR, meta["download_dest"])
        try:
            onnx_path = _maybe_download(meta["download_url"], dest, meta.get("download_sha256", ""))
        except Exception as exc:
            fallback_url = meta.get("download_fallback_url", "")
            if fallback_url and fallback_url != meta["download_url"]:
                logger.warning("Primary %s download failed (%s); trying fallback %s", name, exc, fallback_url)
                try:
                    fb_dest = os.path.join(BASE_DIR, meta["download_fallback_dest"])
                    onnx_path = _maybe_download(fallback_url, fb_dest, "")
                except Exception as fb_exc:
                    LOAD_ERRORS[name] = f"download_failed: {fb_exc}"
                    logger.error("Fallback download failed for %s: %s", name, fb_exc)
                    return None
            else:
                LOAD_ERRORS[name] = f"download_failed: {exc}"
                logger.error("Failed downloading %s ONNX model: %s", name, exc)
                return None
    if not onnx_path:
        return None
    try:
        from onnx_runner import OnnxModelWrapper

        runner = OnnxModelWrapper(
            onnx_path,
            IMAGENET_MEAN,
            IMAGENET_STD,
            image_size=224,
            temperature=meta["temperature"],
            enable_tta=ENABLE_TTA,
        )
        if ENABLE_WARMUP:
            runner.warmup()
        logger.info(
            "Loaded %s via ONNX Runtime (%s, %.2f MB, quantized=%s)",
            name,
            os.path.basename(onnx_path),
            runner.model_size_mb,
            runner.quantized,
        )
        return {
            "runtime": "onnxruntime",
            "quantized": runner.quantized,
            "runner": runner,
            "model_size_mb": runner.model_size_mb,
            "metrics_source": "fp32_validation_reference" if runner.quantized else "fp32_validation",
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
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )
        size_mb = round(os.path.getsize(pth_path) / (1024 * 1024), 2)
        logger.info("Loaded %s via PyTorch (%s, %.2f MB)", name, meta["pth_file"], size_mb)
        return {
            "runtime": "pytorch",
            "quantized": False,
            "net": net,
            "pre": pre,
            "torch": torch,
            "model_size_mb": size_mb,
            "metrics_source": "fp32_validation",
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
        logger.warning("No models loaded! Provide ONNX/PTH weights or set RESNET_MODEL_URL/VIT_MODEL_URL.")


load_models()

raw_origins = os.environ.get("ALLOWED_ORIGINS", "*").strip()
allowed_origins = ["*"] if raw_origins == "*" else [o.strip() for o in raw_origins.split(",") if o.strip()]

app = FastAPI(title="Waste Classifier ML Service", version="2.1.0")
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
    assets_dir = os.path.join(STATIC_DIR, "assets")
    if os.path.isdir(assets_dir):
        app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")
    categories_dir = os.path.join(STATIC_DIR, "categories")
    if os.path.isdir(categories_dir):
        app.mount("/categories", StaticFiles(directory=categories_dir), name="categories")


def _static_png(filename: str):
    path = os.path.join(STATIC_DIR, filename)
    if os.path.exists(path):
        return FileResponse(path, media_type="image/png", headers={"Cache-Control": "public, max-age=86400"})
    raise HTTPException(status_code=404, detail=f"{filename} not found.")


@app.get("/favicon-32.png")
def pwa_favicon_32():
    return _static_png("favicon-32.png")


@app.get("/apple-touch-icon.png")
def pwa_apple_icon():
    return _static_png("apple-touch-icon.png")


@app.get("/icon-192.png")
def pwa_icon_192():
    return _static_png("icon-192.png")


@app.get("/icon-512.png")
def pwa_icon_512():
    return _static_png("icon-512.png")


@app.get("/icon-512-maskable.png")
def pwa_icon_512_maskable():
    return _static_png("icon-512-maskable.png")


@app.get("/logo.jpg")
def pwa_logo():
    path = os.path.join(STATIC_DIR, "logo.jpg")
    if os.path.exists(path):
        return FileResponse(path, media_type="image/jpeg")
    raise HTTPException(status_code=404, detail="Logo not found.")


@app.get("/icon.svg")
def pwa_icon():
    path = os.path.join(STATIC_DIR, "icon.svg")
    if os.path.exists(path):
        return FileResponse(path, media_type="image/svg+xml")
    raise HTTPException(status_code=404, detail="Icon not found.")


@app.get("/manifest.webmanifest")
def pwa_manifest():
    path = os.path.join(STATIC_DIR, "manifest.webmanifest")
    if os.path.exists(path):
        return FileResponse(path, media_type="application/manifest+json")
    raise HTTPException(status_code=404, detail="Manifest not found.")


@app.get("/sw.js")
def pwa_sw():
    path = os.path.join(STATIC_DIR, "sw.js")
    if os.path.exists(path):
        return FileResponse(path, media_type="application/javascript", headers={"Cache-Control": "no-cache"})
    raise HTTPException(status_code=404, detail="Service worker not found.")


def _run_inference(img: Image.Image) -> Dict[str, Any]:
    results = []
    weights_map: Dict[str, float] = {}
    for name, m in MODELS.items():
        weights_map[name] = m["ensemble_weight"]
        if m["runtime"] == "onnxruntime":
            probs, latency_ms = m["runner"].predict_probs(img)
            probs_list = [float(p) for p in probs]
        else:
            torch = m["torch"]
            clean_img = preprocess_pil_image(img, image_size=224)
            x = m["pre"](clean_img).unsqueeze(0)
            t0 = time.perf_counter()
            with torch.no_grad():
                logits = m["net"](x)[0].cpu().numpy()
            probs = softmax(logits, temperature=m["temperature"])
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
                "quantized": m["quantized"],
                "test_accuracy": m["test_accuracy"],
                "test_macro_f1": m["test_macro_f1"],
                "metrics_source": m["metrics_source"],
            }
        )

    ensemble = compute_ensemble(results, CLASSES, model_weights=weights_map)
    return {
        "results": results,
        "ensemble": ensemble,
        "agree": ensemble["agree"],
        "single_model": ensemble["single_model"],
        "tta_enabled": ENABLE_TTA,
        "models_used": ensemble["models_used"],
        "method": ensemble["method"],
    }


@app.get("/")
def root():
    index_path = os.path.join(STATIC_DIR, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path, headers={"Cache-Control": "no-cache"})
    return {
        "service": "waste-classifier-ml-service",
        "status": "ok",
        "models": list(MODELS.keys()),
        "ensemble_active": len(MODELS) >= 2,
        "frontend_url": FRONTEND_URL or None,
    }


@app.get("/config")
def config():
    return {
        "frontend_url": FRONTEND_URL or None,
        "ensemble_method": "weighted_soft_vote" if len(MODELS) >= 2 else "single_model",
        "models": list(MODELS.keys()),
        "single_model": len(MODELS) == 1,
        "classes": CLASSES,
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "models": list(MODELS.keys()),
        "runtimes": {k: v["runtime"] for k, v in MODELS.items()},
        "quantized": {k: v["quantized"] for k, v in MODELS.items()},
        "model_sizes_mb": {k: v["model_size_mb"] for k, v in MODELS.items()},
        "ensemble_active": len(MODELS) >= 2,
        "tta_enabled": ENABLE_TTA,
        "classes": CLASSES,
        "load_errors": LOAD_ERRORS,
    }


@app.get("/benchmark")
def benchmark():
    loaded_names = list(MODELS.keys())
    total_w = sum(MODEL_META[k]["ensemble_weight"] for k in loaded_names) or 1.0
    return {
        "test_split_size": 1473,
        "classes": CLASSES,
        "ensemble_method": "weighted_soft_vote" if len(loaded_names) >= 2 else "single_model",
        "ensemble_active": len(loaded_names) >= 2,
        "models": {
            k: {
                "display_name": v["display_name"],
                "architecture": v["architecture"],
                "test_accuracy": v["test_accuracy"],
                "test_macro_f1": v["test_macro_f1"],
                "per_class_f1": v["per_class_f1"],
                "loaded": k in MODELS,
                "runtime": MODELS[k]["runtime"] if k in MODELS else None,
                "quantized": MODELS[k]["quantized"] if k in MODELS else None,
                "model_size_mb": MODELS[k]["model_size_mb"] if k in MODELS else None,
                "metrics_source": MODELS[k]["metrics_source"] if k in MODELS else "fp32_validation",
                "configured_weight": v["ensemble_weight"],
                "normalized_weight": round(v["ensemble_weight"] / total_w, 4) if k in MODELS else 0.0,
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
        raise HTTPException(
            status_code=413,
            detail=f"Image exceeds maximum allowed size ({MAX_UPLOAD_MB} MB).",
        )

    try:
        img = Image.open(io.BytesIO(data))
        if img.format and img.format.upper() not in ALLOWED_IMAGE_FORMATS:
            raise HTTPException(status_code=400, detail=f"Unsupported image format: {img.format}.")
        img.load()
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}")

    return await anyio.to_thread.run_sync(_run_inference, img)
