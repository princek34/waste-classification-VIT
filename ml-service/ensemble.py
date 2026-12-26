"""Pure preprocessing and dual-model weighted soft-voting ensemble helpers."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence
import numpy as np
from PIL import Image, ImageOps


def preprocess_pil_image(
    image: Image.Image,
    image_size: int = 224,
    background_rgb: tuple[int, int, int] = (255, 255, 255),
) -> Image.Image:
    """Apply EXIF orientation correction, composite alpha onto a clean background, and resize."""
    img = ImageOps.exif_transpose(image)
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        canvas = Image.new("RGB", rgba.size, background_rgb)
        canvas.paste(rgba, mask=rgba.split()[-1])
        img = canvas
    else:
        img = img.convert("RGB")
    return img.resize((image_size, image_size), Image.BILINEAR)


def softmax(logits: Sequence[float] | np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable softmax with optional temperature scaling."""
    temp = max(float(temperature), 1e-4)
    arr = np.asarray(logits, dtype=np.float64) / temp
    shifted = arr - np.max(arr)
    exp = np.exp(shifted)
    return (exp / np.sum(exp)).astype(np.float32)


def compute_ensemble(
    results: List[Dict[str, Any]],
    classes: Sequence[str],
    model_weights: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """
    Combine predictions from all loaded models using weighted soft-voting.

    When 2+ models are active, every model contributes proportionally to its
    normalized validation weight (e.g. Macro F1). When only 1 model is loaded,
    ``agree`` is explicitly ``None`` (never falsely reported as True).
    """
    if not results:
        raise ValueError("Cannot compute ensemble with zero model results.")

    raw_weights = {}
    for r in results:
        name = r["model"]
        w = float((model_weights or {}).get(name, r.get("test_macro_f1", 1.0)))
        raw_weights[name] = max(w, 0.0)

    total_w = sum(raw_weights.values())
    if total_w <= 0:
        norm_weights = {r["model"]: 1.0 / len(results) for r in results}
    else:
        norm_weights = {name: w / total_w for name, w in raw_weights.items()}

    combined = {c: 0.0 for c in classes}
    contributions = {}
    for r in results:
        name = r["model"]
        w = norm_weights[name]
        probs = r.get("probabilities", {})
        for c in classes:
            combined[c] += w * float(probs.get(c, 0.0))
        contributions[name] = {
            "label": r["label"],
            "confidence": round(float(r["confidence"]), 6),
            "weight": round(w, 4),
        }

    # Normalize against minor floating-point drift
    prob_sum = sum(combined.values())
    if prob_sum > 0:
        combined = {c: float(v / prob_sum) for c, v in combined.items()}

    winner = max(classes, key=lambda c: combined[c])
    winner_conf = float(combined[winner])

    for r in results:
        name = r["model"]
        w = norm_weights[name]
        contributions[name]["weighted_vote_for_winner"] = round(
            w * float(r.get("probabilities", {}).get(winner, 0.0)), 4
        )

    single_model = len(results) == 1
    labels = {r["label"] for r in results}
    agree: Optional[bool] = None if single_model else (len(labels) == 1)

    return {
        "model": "ensemble",
        "method": "single_model" if single_model else "weighted_soft_vote",
        "label": winner,
        "confidence": winner_conf,
        "probabilities": combined,
        "weights_used": {k: round(v, 4) for k, v in norm_weights.items()},
        "contributions": contributions,
        "agree": agree,
        "single_model": single_model,
        "models_used": [r["model"] for r in results],
    }
