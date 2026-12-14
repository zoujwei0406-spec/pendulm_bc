"""Platform selection tests without a GPU, OS-specific fonts, or a display."""

import argparse
import io
import os
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

import torch

from benchmark_blip import clear_device_cache, synchronize
from devices import cli_device, resolve_device
from plot_phase4 import resolve_font


class DeviceTests(unittest.TestCase):
    def test_auto_priority_and_explicit_override(self):
        for cuda, mps, expected in [(True, True, "cuda"), (True, False, "cuda"),
                                    (False, True, "mps"), (False, False, "cpu")]:
            with self.subTest(cuda=cuda, mps=mps), patch.object(torch.cuda, "is_available", return_value=cuda), \
                    patch.object(torch.backends, "mps", create=True) as backend:
                backend.is_available.return_value = mps
                self.assertEqual(resolve_device(), expected)
                self.assertEqual(resolve_device("cpu"), "cpu")
                if mps:
                    self.assertEqual(resolve_device("mps"), "mps")
                if cuda:
                    self.assertEqual(resolve_device("cuda"), "cuda")

    def test_no_mps_backend(self):
        with patch.object(torch.cuda, "is_available", return_value=False), patch.object(torch.backends, "mps", None, create=True):
            self.assertEqual(resolve_device(), "cpu")

    def test_unavailable_accelerator_is_not_silently_ignored(self):
        for device in ("cuda", "mps"):
            stderr = io.StringIO()
            with self.subTest(device=device), patch.object(torch.cuda, "is_available", return_value=False), \
                    patch.object(torch.backends, "mps", None, create=True), redirect_stderr(stderr):
                with self.assertRaises(SystemExit) as error:
                    cli_device(argparse.ArgumentParser(), device)
                self.assertEqual(error.exception.code, 2)
                self.assertIn(device.upper(), stderr.getvalue())
                self.assertIn("--device cpu", stderr.getvalue())

    def test_benchmark_synchronization_and_cleanup(self):
        with patch.object(torch, "cuda") as cuda, patch.object(torch, "mps", create=True) as mps:
            for name in ("cpu", "cuda", "mps"):
                synchronize(torch.device(name))
                clear_device_cache(name)
            cuda.synchronize.assert_called_once_with(torch.device("cuda"))
            cuda.empty_cache.assert_called_once_with()
            mps.synchronize.assert_called_once_with()
            mps.empty_cache.assert_called_once_with()


class FontTests(unittest.TestCase):
    def resolved(self, system, available, requested=None):
        with patch("plot_phase4.platform.system", return_value=system), \
                patch.object(Path, "is_file", lambda p: p.name in available), \
                patch("plot_phase4.ImageFont.truetype"):
            return Path(resolve_font(requested))

    def test_macos_priority_and_fallback(self):
        self.assertEqual(self.resolved("Darwin", {"Hiragino Sans GB.ttc", "PingFang.ttc"}).name,
                         "Hiragino Sans GB.ttc")
        self.assertEqual(self.resolved("Darwin", {"Songti.ttc", "PingFang.ttc"}).name, "PingFang.ttc")

    def test_windows_font_directory(self):
        with patch.dict(os.environ, {"WINDIR": "custom-windows"}):
            self.assertEqual(self.resolved("Windows", {"msyh.ttf", "simsun.ttc"}),
                             Path("custom-windows") / "Fonts" / "msyh.ttf")

    def test_linux_candidates(self):
        self.assertEqual(self.resolved("Linux", {"NotoSansCJK-Regular.ttc", "wqy-zenhei.ttc"}).name,
                         "NotoSansCJK-Regular.ttc")
        self.assertEqual(self.resolved("Linux", {"wqy-zenhei.ttc"}).name, "wqy-zenhei.ttc")

    def test_invalid_font_file_falls_back(self):
        with patch("plot_phase4.platform.system", return_value="Windows"), \
                patch.object(Path, "is_file", return_value=True), \
                patch("plot_phase4.ImageFont.truetype", side_effect=[OSError(), object()]):
            self.assertEqual(Path(resolve_font()).name, "msyh.ttf")

    def test_override_and_errors(self):
        self.assertEqual(self.resolved("Linux", {"font.ttc", "wqy-zenhei.ttc"}, "font.ttc"), Path("font.ttc"))
        with self.assertRaisesRegex(ValueError, "--font"):
            self.resolved("Linux", set())
        with self.assertRaisesRegex(ValueError, "--font"):
            self.resolved("Windows", {"msyh.ttc"}, "absent.ttf")


if __name__ == "__main__":
    unittest.main()
