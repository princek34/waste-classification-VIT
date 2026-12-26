"""
Export PyTorch checkpoints (resnet50_best.pth / vit_best.pth) to exact FP32 ONNX
(preferred for zero accuracy loss) and optional INT8 ONNX, run multi-probe numerical
parity checks, and record SHA-256 checksums in model_manifest.json.

Usage:
    cd ml-service
    pip install -r requirements.txt
    python export_onnx.py
"""

import argparse
import hashlib
import json
import os
from typing import Any, Dict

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


def verify_onnx_parity(pt_model: nn.Module, onnx_path: str, probes: np.ndarray) -> Dict[str, Any]:
    """Compare ONNX outputs against PyTorch FP32 across multiple input probes."""
    import onnxruntime as ort

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name

    max_diff = 0.0
    mean_diffs = []
    cos_sims = []
    top1_matches = 0
    total = probes.shape[0]

    for i in range(total):
        sample = probes[i : i + 1]
        with torch.no_grad():
            pt_logits = pt_model(torch.from_numpy(sample)).numpy()
        ort_logits = sess.run([out_name], {in_name: sample})[0]

        diff = np.abs(pt_logits - ort_logits)
        max_diff = max(max_diff, float(diff.max()))
        mean_diffs.append(float(diff.mean()))

        pf = pt_logits.reshape(-1).astype(np.float64)
        of = ort_logits.reshape(-1).astype(np.float64)
        denom = max(np.linalg.norm(pf) * np.linalg.norm(of), 1e-12)
        cos_sims.append(float(np.dot(pf, of) / denom))

        if int(np.argmax(pt_logits, axis=1)[0]) == int(np.argmax(ort_logits, axis=1)[0]):
            top1_matches += 1

    return {
        "probes_tested": total,
        "top1_match_rate": round(top1_matches / max(total, 1), 4),
        "max_abs_logit_diff": round(max_diff, 6),
        "mean_abs_logit_diff": round(float(np.mean(mean_diffs)), 6),
        "min_cosine_similarity": round(float(np.min(cos_sims)), 6),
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
    probes = np.concatenate(
        [
            rng.standard_normal((8, 3, 224, 224), dtype=np.float32),
            np.zeros((1, 3, 224, 224), dtype=np.float32),
            np.ones((1, 3, 224, 224), dtype=np.float32),
        ],
        axis=0,
    )
    dummy = torch.from_numpy(probes[:1])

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
    fp32_parity = verify_onnx_parity(model, fp32_path, probes)
    print(f"[OK] Exported EXACT FP32 {fp32_path} ({fp32_mb:.2f} MB) | parity={fp32_parity}")

    if fp32_parity["top1_match_rate"] < 1.0 or fp32_parity["min_cosine_similarity"] < 0.9999:
        raise RuntimeError(f"FP32 ONNX parity check failed for {name}: {fp32_parity}")

    info: Dict[str, Any] = {
        "model": name,
        "recommended_artifact": os.path.basename(fp32_path),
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
        int8_parity = verify_onnx_parity(model, int8_path, probes)
        print(
            f"[OK] Exported INT8 fallback {int8_path} ({int8_mb:.2f} MB, "
            f"{fp32_mb / max(int8_mb, 1e-6):.1f}x smaller) | parity={int8_parity}"
        )
        if int8_parity["top1_match_rate"] < 1.0:
            print(
                f"[WARN] INT8 quantized {name} diverged from FP32 on "
                f"{int((1 - int8_parity['top1_match_rate']) * int8_parity['probes_tested'])}/"
                f"{int8_parity['probes_tested']} probes — keep FP32 for exact accuracy!"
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
    parser.add_argument("--no-quantize", action="store_true", help="Skip INT8 fallback export.")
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
    print(f"[OK] Wrote parity report & SHA-256 manifest to {manifest_path}")


if __name__ == "__main__":
    main()
