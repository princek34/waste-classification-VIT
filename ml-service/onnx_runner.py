import os
import time
import numpy as np
from PIL import Image, ImageOps

from ensemble import preprocess_pil_image, softmax


class OnnxModelWrapper:
    """Accuracy-first, low-memory ONNX Runtime inference wrapper (no PyTorch needed)."""

    def __init__(
        self,
        model_path: str,
        mean,
        std,
        image_size: int = 224,
        temperature: float = 1.0,
        enable_tta: bool = True,
    ):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, int(os.environ.get("OMP_NUM_THREADS", "1")))
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # Keep peak RAM low so FP32 ResNet-50 fits comfortably inside 512 MB containers
        opts.enable_mem_pattern = False
        opts.enable_cpu_mem_arena = False

        self.session = ort.InferenceSession(
            model_path,
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.image_size = image_size
        self.temperature = max(float(temperature), 1e-4)
        self.enable_tta = bool(enable_tta)
        self.mean = np.array(mean, dtype=np.float32).reshape(1, 3, 1, 1)
        self.std = np.array(std, dtype=np.float32).reshape(1, 3, 1, 1)
        self.model_size_mb = round(os.path.getsize(model_path) / (1024 * 1024), 2)
        self.quantized = "int8" in os.path.basename(model_path).lower()

    def _encode_pil(self, img: Image.Image) -> np.ndarray:
        arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = np.transpose(arr, (2, 0, 1))[None, ...]
        return (arr - self.mean) / self.std

    def _run_logits(self, img: Image.Image) -> np.ndarray:
        tensor = self._encode_pil(img)
        return self.session.run([self.output_name], {self.input_name: tensor})[0][0]

    def warmup(self):
        dummy = np.zeros((1, 3, self.image_size, self.image_size), dtype=np.float32)
        self.session.run([self.output_name], {self.input_name: dummy})

    def predict_probs(self, image: Image.Image):
        """
        Run exact normalized inference matching training (Resize 224x224 + ImageNet norm).
        When enable_tta=True, averages probabilities of the original and horizontally flipped
        view (all 4 waste categories are horizontally invariant) for improved robustness.
        """
        clean = preprocess_pil_image(image, image_size=self.image_size)
        t0 = time.perf_counter()
        probs = softmax(self._run_logits(clean), temperature=self.temperature)
        if self.enable_tta:
            flipped = ImageOps.mirror(clean)
            probs_flip = softmax(self._run_logits(flipped), temperature=self.temperature)
            probs = ((probs + probs_flip) * 0.5).astype(np.float32)
            probs = probs / float(np.sum(probs))
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return probs, latency_ms
