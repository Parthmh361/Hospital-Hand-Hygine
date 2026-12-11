"""python get_models.py: downloads the models too big for GitHub (3.1 GB) into weights/ and checks each file.

Run it again if a download breaks; finished files are kept. All three are Apache 2.0.
The second opinion also needs llama.cpp for Windows, release b13146, unpacked into .cache/llama/bin:
https://github.com/ggml-org/llama.cpp/releases/tag/b13146 (files *-bin-win-cuda-12.4-x64.zip, both of them)
"""
import hashlib
import urllib.request
from pathlib import Path

WEIGHTS = Path(__file__).resolve().parent / "weights"
QWEN = "Qwen/Qwen3-VL-2B-Instruct-GGUF/resolve/52d6c8ffea26cc873ac5ad116f8631268d7eb503/"
DEPTH = "depth-anything/Depth-Anything-V2-Small-hf/resolve/5426e4f0f36572d16453bbda7a8389317b1bef99/"
SIGLIP = "google/siglip2-base-patch16-224/resolve/75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2/"
FILES = {
    "vlm/2b.gguf": (QWEN + "Qwen3VL-2B-Instruct-Q4_K_M.gguf", "089d75c52f4b7ffc56ba998ffc50aae89fcafc755f9e7208aacca281dca6c2ae"),
    "vlm/2b-mmproj.gguf": (QWEN + "mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf", "f9a68fabba69c3b81e153367b2c7521030b0fa8bb0de400c9599c8e6725f9c82"),
    "depth-small/config.json": (DEPTH + "config.json", "c56698d3643dde1f83ea2212759e6b31a22b8f827246a36dd007ee8a22b3ff75"),
    "depth-small/model.safetensors": (DEPTH + "model.safetensors", "3152477ce0d8d6978d76b995120de97cb5b928701fd0f817769f59e249a16b70"),
    "siglip/config.json": (SIGLIP + "config.json", "fe8b5fe6d5734360678fd71c11c21e1ea3364bd8598d34295d9206335973ffd7"),
    "siglip/model.safetensors": (SIGLIP + "model.safetensors", "612923381c76ec5a9bed335d1c48827e3f2e506ac31b044b63b2031fadee6a0b"),
}


def right(path, sha256):
    if not path.exists():
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == sha256


if __name__ == "__main__":
    for name, (url, sha256) in FILES.items():
        path = WEIGHTS / name
        if not right(path, sha256):
            print("downloading", name, flush=True)
            path.parent.mkdir(parents=True, exist_ok=True)
            part = path.with_name(path.name + ".part")
            urllib.request.urlretrieve("https://huggingface.co/" + url, part)
            if not right(part, sha256):
                part.unlink()
                raise SystemExit(f"{name}: the download is damaged or not the expected file. Run this again.")
            part.replace(path)
        print("ok", name, flush=True)
