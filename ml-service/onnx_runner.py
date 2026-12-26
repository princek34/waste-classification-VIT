import os
import time
import numpy as np
from PIL import Image


class OnnxModelWrapper:
    """Lean ONNX Runtime inference wrapper (no PyTorch needed on Render Free Tier)."""

    def __init__(self, model_path: str, mean, std, image_size: int = 224):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, int(os.environ.get("OMP_NUM_THREADS", "1")))
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.session = ort.InferenceSession(
            model_path,
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.image_size = image_size
        self.mean = np.array(mean, dtype=np.float32).reshape(1, 3, 1, 1)
        self.std = np.array(std, dtype=np.float32).reshape(1, 3, 1, 1)
        self.model_size_mb = round(os.path.getsize(model_path) / (1024 * 1024), 2)

    def predict_probs(self, image: Image.Image):
        img = image.convert("RGB").resize((self.image_size, self.image_size), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = np.transpose(arr, (2, 0, 1))[None, ...]
        tensor = (arr - self.mean) / self.std

        t0 = time.perf_counter()
        logits = self.session.run([self.output_name], {self.input_name: tensor})[0][0]
        shifted = logits - np.max(logits)
        exp = np.exp(shifted)
        probs = exp / np.sum(exp)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return probs, latency_ms
