# SPDX-License-Identifier: AGPL-3.0-or-later
# AI Nation, 2026-12-07

import runpy
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

# Load the real source without installing the ML stack or querying local hardware.
SOURCE = Path(__file__).resolve().parents[1] / "src" / "heretic" / "system.py"
with patch.dict(
    sys.modules, {k: MagicMock() for k in ("torch", "cpuinfo", "accelerate.utils")}
):
    probes = runpy.run_path(str(SOURCE))


class DriverTests(unittest.TestCase):
    @patch("platform.system", return_value="Windows")
    def test_timeout_is_bounded_and_nonfatal(self, _platform):
        for vendor in ("nvidia", "amdgpu", "xpu", "npu", "mps"):
            with (
                self.subTest(vendor=vendor),
                patch(
                    "subprocess.check_output",
                    side_effect=subprocess.TimeoutExpired("probe", 5),
                ) as call,
            ):
                self.assertIsNone(probes[f"get_{vendor}_driver_version"]())
                self.assertEqual(call.call_count, 2 if vendor == "amdgpu" else 1)
                for invocation in call.call_args_list:
                    self.assertEqual(invocation.kwargs["timeout"], 5)

    def test_amd_fallback_after_timeout(self):
        with patch(
            "subprocess.check_output",
            side_effect=[
                subprocess.TimeoutExpired("amd-smi", 5),
                "Driver version: 6.2\n",
            ],
        ):
            self.assertEqual(probes["get_amdgpu_driver_version"](), "6.2")

    def test_successful_probe(self):
        with patch("subprocess.check_output", return_value="555.00\n555.00\n"):
            self.assertEqual(probes["get_nvidia_driver_version"](), "555.00")

    def test_unavailable_probe(self):
        for error in (
            PermissionError(),
            FileNotFoundError(),
            subprocess.CalledProcessError(1, "probe"),
        ):
            with (
                self.subTest(error=error),
                patch("subprocess.check_output", side_effect=error),
            ):
                self.assertIsNone(probes["get_nvidia_driver_version"]())


if __name__ == "__main__":
    unittest.main()
