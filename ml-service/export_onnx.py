"""
Export PyTorch checkpoints (resnet50_best.pth / vit_best.pth) to FP32 and INT8 ONNX,
verify numerical parity, record SHA-256 checksums, and optionally clean FP32 intermediates.

Usage:
    cd ml-service
    pip install -r requirements.txt
    python export_onnx.py
    python export_onnx.py --cleanup-fp32
"""

import argparse
import hashlib
import json
import os
from typing import Dict, Any

import numpy as np
import torch
import torch.nn as nn
from torchvision import models

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(BASE_DIR, "classes.json"), encoding="utf-8") as f:
    CLASSES = json.load(f)
N = len(CLASSES)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_onnx_parity(pt_model: nn.Module, onnx_path: str, sample: np.ndarray) -> Dict[str, Any]:
    import onnxruntime as ort

    with torch.no_grad():
        pt_logits = pt_model(torch.from_numpy(sample)).numpy()

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    ort_logits = sess.run([out_name], {in_name: sample})[0]

    abs_diff = np.abs(pt_logits - ort_logits)
    pt_flat = pt_logits.reshape(-1).astype(np.float64)
    ort_flat = ort_logits.reshape(-1).astype(np.float64)
    denom = max(np.linalg.norm(pt_flat) * np.linalg.norm(ort_flat), 1e-12)
    cos_sim = float(np.dot(pt_flat, ort_flat) / denom)
    top1_match = bool(np.argmax(pt_logits, axis=1)[0] == np.argmax(ort_logits, axis=1)[0])

    return {
        "max_abs_logit_diff": round(float(abs_diff.max()), 6),
        "mean_abs_logit_diff": round(float(abs_diff.mean()), 6),
        "cosine_similarity": round(cos_sim, 6),
        "top1_match_on_probe": top1_match,
    }


def export_model(
    name: str,
    model: nn.Module,
    pth_path: str,
    quantize: bool = True,
    cleanup_fp32: bool = False,
) -> Dict[str, Any] | None:
    if not os.path.exists(pth_path):
        print(f"[SKIP] {pth_path} not found.")
        return None

    state = torch.load(pth_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()

    fp32_path = os.path.join(BASE_DIR, f"{name}_best.onnx")
    rng = np.random.default_rng(42)
    probe = rng.standard_normal((1, 3, 224, 224), dtype=np.float32)
    dummy = torch.from_numpy(probe)

    export_kwargs = dict(
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
    )
    try:
        torch.onnx.export(model, dummy, fp32_path, dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model, dummy, fp32_path, **export_kwargs)

    fp32_mb = os.path.getsize(fp32_path) / (1024 * 1024)
    fp32_parity = verify_onnx_parity(model, fp32_path, probe)
    print(f"[OK] Exported {fp32_path} ({fp32_mb:.2f} MB) | parity={fp32_parity}")

    info: Dict[str, Any] = {
        "model": name,
        "fp32_file": os.path.basename(fp32_path),
        "fp32_mb": round(fp32_mb, 2),
        "fp32_sha256": sha256_file(fp32_path),
        "fp32_parity": fp32_parity,
    }

    if quantize:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        int8_path = os.path.join(BASE_DIR, f"{name}_best_int8.onnx")
        quantize_dynamic(fp32_path, int8_path, weight_type=QuantType.QUInt8)
        int8_mb = os.path.getsize(int8_path) / (1024 * 1024)
        int8_parity = verify_onnx_parity(model, int8_path, probe)
        print(
            f"[OK] Quantized {int8_path} ({int8_mb:.2f} MB, "
            f"{fp32_mb / max(int8_mb, 1e-6):.1f}x smaller) | parity={int8_parity}"
        )
        info.update(
            {
                "int8_file": os.path.basename(int8_path),
                "int8_mb": round(int8_mb, 2),
                "int8_sha256": sha256_file(int8_path),
                "int8_parity": int8_parity,
            }
        )
        if cleanup_fp32 and os.path.exists(fp32_path):
            os.remove(fp32_path)
            print(f"[CLEAN] Removed {fp32_path}")

    return info


def main():
    parser = argparse.ArgumentParser(description="Export Waste Classifier models to ONNX.")
    parser.add_argument("--no-quantize", action="store_true", help="Skip INT8 quantization.")
    parser.add_argument("--cleanup-fp32", action="store_true", help="Delete FP32 .onnx after INT8 export.")
    args = parser.parse_args()

    manifest: Dict[str, Any] = {"classes": CLASSES, "models": {}}

    resnet = models.resnet50()
    resnet.fc = nn.Linear(resnet.fc.in_features, N)
    res_info = export_model(
        "resnet50",
        resnet,
        os.path.join(BASE_DIR, "resnet50_best.pth"),
        quantize=not args.no_quantize,
        cleanup_fp32=args.cleanup_fp32,
    )
    if res_info:
        manifest["models"]["resnet50"] = res_info

    vit_path = os.path.join(BASE_DIR, "vit_best.pth")
    if os.path.exists(vit_path):
        import timm

        vit = timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=N)
        vit_info = export_model(
            "vit",
            vit,
            vit_path,
            quantize=not args.no_quantize,
            cleanup_fp32=args.cleanup_fp32,
        )
        if vit_info:
            manifest["models"]["vit"] = vit_info
    else:
        print(f"[SKIP] {vit_path} not found (place vit_best.pth here to export dual-model ViT ONNX).")

    manifest_path = os.path.join(BASE_DIR, "model_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"[OK] Wrote checksums & parity report to {manifest_path}")


if __name__ == "__main__":
    main()
