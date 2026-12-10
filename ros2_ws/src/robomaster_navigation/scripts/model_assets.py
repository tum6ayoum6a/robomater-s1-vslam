"""Pinned public safetensors assets; no model code is fetched or executed."""

import hashlib
from pathlib import Path

MODEL = "depth-anything/Depth-Anything-V2-Small-hf"
REVISION = "5426e4f0f36572d16453bbda7a8389317b1bef99"
FILES = {
    "config.json": "c56698d3643dde1f83ea2212759e6b31a22b8f827246a36dd007ee8a22b3ff75",
    "preprocessor_config.json": "d41175c0d889477ca8fc67191e540faef14baf6275157b3fdecf78469e6bbf84",
    "model.safetensors": "3152477ce0d8d6978d76b995120de97cb5b928701fd0f817769f59e249a16b70",
}


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def validate(root):
    for name, expected in FILES.items():
        path = Path(root) / name
        if not path.is_file() or digest(path) != expected:
            raise RuntimeError(
                f"Missing or invalid {name}; run ./ros2_ws/tools/setup_camera_map.py"
            )
