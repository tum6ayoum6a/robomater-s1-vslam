#!/usr/bin/env python3
"""Probe OpenGL and launch the complete stack with one consistent renderer environment."""

import argparse
import json
import os
import subprocess
from pathlib import Path


def probe(env):
    try:
        result = subprocess.run(
            ["glxinfo", "-B"], env=env, capture_output=True, text=True, timeout=6
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    for line in result.stdout.splitlines():
        if line.startswith("OpenGL renderer string:") and result.returncode == 0:
            return line.split(":", 1)[1].strip()
    return None


def hardware(renderer):
    return bool(renderer) and not any(
        x in renderer.lower() for x in ("llvmpipe", "softpipe", "swrast", "software rasterizer")
    )


def select_environment(mode, original, probe_fn=probe):
    """Prefer discrete NVIDIA; probe before selecting and keep a hardware fallback."""
    base = original.copy()
    base.pop("LIBGL_ALWAYS_SOFTWARE", None)
    base.pop("__NV_PRIME_RENDER_OFFLOAD", None)
    base.pop("__GLX_VENDOR_LIBRARY_NAME", None)
    attempts = []
    candidates = []
    if mode in ("auto", "gpu", "nvidia"):
        nvidia = base.copy()
        nvidia["__NV_PRIME_RENDER_OFFLOAD"] = "1"
        nvidia["__GLX_VENDOR_LIBRARY_NAME"] = "nvidia"
        candidates.append(("nvidia", nvidia))
    if mode in ("auto", "gpu", "integrated"):
        integrated = base.copy()
        integrated["DRI_PRIME"] = "0"
        candidates.append(("integrated", integrated))
    for backend, env in candidates:
        renderer = probe_fn(env)
        attempts.append({"backend": backend, "renderer": renderer})
        # PRIME may silently fall back to another vendor; explicit NVIDIA must verify it.
        if hardware(renderer) and (backend != "nvidia" or "nvidia" in renderer.lower()):
            return env, {
                "requested": mode,
                "selected": "gpu",
                "backend": backend,
                "renderer": renderer,
                "attempts": attempts,
            }
    if mode not in ("auto", "software"):
        raise RuntimeError(
            "Requested GPU renderer unavailable; use rendering:=auto or rendering:=software."
        )
    env = base.copy()
    env["LIBGL_ALWAYS_SOFTWARE"] = "1"
    renderer = probe_fn(env)
    return env, {
        "requested": mode,
        "selected": "software",
        "backend": "software",
        "renderer": renderer,
        "attempts": attempts,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", choices=["auto", "gpu", "nvidia", "integrated", "software"], default="auto"
    )
    parser.add_argument("--probe-only", action="store_true")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    try:
        env, info = select_environment(args.mode, os.environ)
    except RuntimeError as error:
        parser.exit(1, str(error) + "\n")
    output = Path(__file__).resolve().parents[2] / "artifacts/rendering"
    output.mkdir(parents=True, exist_ok=True)
    (output / "latest.json").write_text(json.dumps(info, indent=2) + "\n")
    print("OpenGL: " + json.dumps(info), flush=True)
    if args.probe_only:
        return
    cmd = args.command
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        parser.error("launch command required")
    os.execvpe(cmd[0], cmd, env)


if __name__ == "__main__":
    main()
