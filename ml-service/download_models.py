"""Build-time downloader for ONNX model artifacts with optional SHA-256 verification."""

import hashlib
import os
import urllib.request


def download_and_verify(url: str, dest: str, expected_sha256: str = "") -> None:
    if not url:
        return
    if not (url.startswith("https://") or url.startswith("http://")):
        raise ValueError(f"Unsupported model URL scheme: {url}")

    print(f"Downloading {dest} from {url} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "docker-build"})
    data = urllib.request.urlopen(req, timeout=180).read()

    if expected_sha256:
        actual = hashlib.sha256(data).hexdigest().lower()
        if actual != expected_sha256.lower():
            raise ValueError(
                f"SHA-256 mismatch for {dest}: expected {expected_sha256}, got {actual}"
            )

    with open(dest, "wb") as f:
        f.write(data)
    print(f"Saved {dest} ({len(data) / (1024 * 1024):.2f} MB)")


def main() -> None:
    download_and_verify(
        os.environ.get("RESNET_MODEL_URL", "").strip(),
        "/app/resnet50_best_int8.onnx",
        os.environ.get("RESNET_MODEL_SHA256", "").strip(),
    )
    download_and_verify(
        os.environ.get("VIT_MODEL_URL", "").strip(),
        "/app/vit_best_int8.onnx",
        os.environ.get("VIT_MODEL_SHA256", "").strip(),
    )


if __name__ == "__main__":
    main()
