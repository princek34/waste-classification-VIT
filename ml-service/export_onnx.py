"""
Export PyTorch checkpoints (resnet50_best.pth / vit_best.pth) to FP32 and INT8 ONNX
so the FastAPI ML service fits comfortably inside Render Free Tier (512 MB RAM).

Usage:
    cd ml-service
    pip install -r requirements.txt onnx onnxruntime
    python export_onnx.py
"""

import json
import os
import torch
import torch.nn as nn
from torchvision import models

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CLASSES = json.load(open(os.path.join(BASE_DIR, "classes.json"), encoding="utf-8"))
N = len(CLASSES)


def export_model(name: str, model: nn.Module, pth_path: str, quantize: bool = True):
    if not os.path.exists(pth_path):
        print(f"[SKIP] {pth_path} not found.")
        return
    state = torch.load(pth_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()

    fp32_path = os.path.join(BASE_DIR, f"{name}_best.onnx")
    dummy = torch.randn(1, 3, 224, 224)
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
    print(f"[OK] Exported {fp32_path} ({fp32_mb:.2f} MB)")

    if quantize:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        int8_path = os.path.join(BASE_DIR, f"{name}_best_int8.onnx")
        quantize_dynamic(fp32_path, int8_path, weight_type=QuantType.QUInt8)
        int8_mb = os.path.getsize(int8_path) / (1024 * 1024)
        print(f"[OK] Quantized {int8_path} ({int8_mb:.2f} MB, {fp32_mb / max(int8_mb, 1e-6):.1f}x smaller)")


def main():
    resnet = models.resnet50()
    resnet.fc = nn.Linear(resnet.fc.in_features, N)
    export_model("resnet50", resnet, os.path.join(BASE_DIR, "resnet50_best.pth"))

    vit_path = os.path.join(BASE_DIR, "vit_best.pth")
    if os.path.exists(vit_path):
        import timm

        vit = timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=N)
        export_model("vit", vit, vit_path)
    else:
        print(f"[SKIP] {vit_path} not found (optional).")


if __name__ == "__main__":
    main()
