"""Build-time downloader preferring exact FP32 ONNX models with graceful INT8 fallback."""

import hashlib
import os
import urllib.error
import urllib.request


def _fetch_bytes(url: str, expected_sha256: str = "") -> bytes:
    if not (url.startswith("https://") or url.startswith("http://")):
        raise ValueError(f"Unsupported model URL scheme: {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "docker-build"})
    data = urllib.request.urlopen(req, timeout=180).read()
    if expected_sha256:
        actual = hashlib.sha256(data).hexdigest().lower()
        if actual != expected_sha256.lower():
            raise ValueError(f"SHA-256 mismatch for {url}: expected {expected_sha256}, got {actual}")
    return data


def download_preferred(
    fp32_url: str,
    fp32_dest: str,
    fp32_sha: str,
    int8_url: str,
    int8_dest: str,
    int8_sha: str,
) -> None:
    # Prefer exact FP32 ONNX first so zero quantization accuracy drop occurs
    if fp32_url:
        try:
            print(f"[FP32] Downloading exact model from {fp32_url} ...")
            data = _fetch_bytes(fp32_url, fp32_sha)
            with open(fp32_dest, "wb") as f:
                f.write(data)
            print(f"[OK] Saved exact FP32 model {fp32_dest} ({len(data) / (1024 * 1024):.2f} MB)")
            return
        except urllib.error.HTTPError as exc:
            print(f"[FALLBACK] FP32 model unavailable ({exc.code}); checking INT8 fallback...")
        except Exception as exc:
            print(f"[FALLBACK] FP32 download failed ({exc}); checking INT8 fallback...")

    if int8_url:
        print(f"[INT8] Downloading fallback model from {int8_url} ...")
        data = _fetch_bytes(int8_url, int8_sha)
        with open(int8_dest, "wb") as f:
            f.write(data)
        print(f"[OK] Saved INT8 model {int8_dest} ({len(data) / (1024 * 1024):.2f} MB)")


def main() -> None:
    download_preferred(
        os.environ.get("RESNET_FP32_URL", "").strip(),
        "/app/resnet50_best.onnx",
        os.environ.get("RESNET_FP32_SHA256", "").strip(),
        os.environ.get("RESNET_MODEL_URL", "").strip(),
        "/app/resnet50_best_int8.onnx",
        os.environ.get("RESNET_MODEL_SHA256", "").strip(),
    )
    download_preferred(
        os.environ.get("VIT_FP32_URL", "").strip(),
        "/app/vit_best.onnx",
        os.environ.get("VIT_FP32_SHA256", "").strip(),
        os.environ.get("VIT_MODEL_URL", "").strip(),
        "/app/vit_best_int8.onnx",
        os.environ.get("VIT_MODEL_SHA256", "").strip(),
    )


if __name__ == "__main__":
    main()
