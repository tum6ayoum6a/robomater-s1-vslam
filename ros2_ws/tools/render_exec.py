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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["auto", "gpu", "nvidia", "software"], default="auto")
    parser.add_argument("--probe-only", action="store_true")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    env = os.environ.copy()
    env.pop("LIBGL_ALWAYS_SOFTWARE", None)
    if args.mode == "nvidia":
        env["__NV_PRIME_RENDER_OFFLOAD"] = "1"
        env["__GLX_VENDOR_LIBRARY_NAME"] = "nvidia"
    renderer = probe(env) if args.mode != "software" else None
    selected = "gpu" if hardware(renderer) else "software"
    if args.mode in ("gpu", "nvidia") and selected != "gpu":
        parser.exit(
            1, "Requested GPU renderer unavailable; use rendering:=auto or rendering:=software.\n"
        )
    if args.mode == "software" or selected == "software":
        selected = "software"
        env["LIBGL_ALWAYS_SOFTWARE"] = "1"
        env.pop("__NV_PRIME_RENDER_OFFLOAD", None)
        env.pop("__GLX_VENDOR_LIBRARY_NAME", None)
        renderer = probe(env)
    info = {"requested": args.mode, "selected": selected, "renderer": renderer}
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
