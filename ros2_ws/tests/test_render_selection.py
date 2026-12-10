import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from render_exec import select_environment


class TestSelection(unittest.TestCase):
    def test_auto_prefers_available_nvidia(self):
        calls = []

        def probe(env):
            calls.append(env)
            return "NVIDIA GeForce RTX 3050"

        env, info = select_environment("auto", {"LIBGL_ALWAYS_SOFTWARE": "1"}, probe)
        self.assertEqual(info["backend"], "nvidia")
        self.assertEqual(len(calls), 1)
        self.assertEqual(env["__NV_PRIME_RENDER_OFFLOAD"], "1")
        self.assertNotIn("LIBGL_ALWAYS_SOFTWARE", env)

    def test_unavailable_nvidia_falls_back_to_integrated_gpu(self):
        def probe(env):
            return (
                None if env.get("__GLX_VENDOR_LIBRARY_NAME") == "nvidia" else "Mesa Intel Graphics"
            )

        env, info = select_environment("auto", {}, probe)
        self.assertEqual(info["backend"], "integrated")
        self.assertNotIn("__NV_PRIME_RENDER_OFFLOAD", env)
        self.assertEqual(len(info["attempts"]), 2)

    def test_explicit_nvidia_rejects_silent_intel_fallback(self):
        with self.assertRaises(RuntimeError):
            select_environment("nvidia", {}, lambda env: "Mesa Intel Graphics")

    def test_software_cleanup_and_fallback(self):
        for mode in ("auto", "software"):
            env, info = select_environment(
                mode,
                {"__NV_PRIME_RENDER_OFFLOAD": "1", "__GLX_VENDOR_LIBRARY_NAME": "nvidia"},
                lambda env: "llvmpipe",
            )
            self.assertEqual(info["selected"], "software")
            self.assertEqual(env["LIBGL_ALWAYS_SOFTWARE"], "1")
            self.assertNotIn("__GLX_VENDOR_LIBRARY_NAME", env)

    def test_integrated_can_be_requested_without_nvidia_probe(self):
        env, info = select_environment("integrated", {}, lambda env: "Mesa Intel Graphics")
        self.assertEqual(info["backend"], "integrated")
        self.assertEqual(len(info["attempts"]), 1)


if __name__ == "__main__":
    unittest.main()
