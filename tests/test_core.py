import unittest
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gpu_inventory.core import classify_vram, parse_nvidia_smi_csv

class InventoryTests(unittest.TestCase):
    def test_parse_nvidia_csv(self):
        text = "index, name, memory.total [MiB], memory.used [MiB], driver_version, cuda_version\n0, RTX 4090, 24564 MiB, 100 MiB, 560.1, 12.4\n"
        rows = parse_nvidia_smi_csv(text)
        self.assertEqual(rows[0]["name"], "RTX 4090")
        self.assertEqual(rows[0]["memory_total_mib"], 24564)

    def test_vram_tiers(self):
        self.assertEqual(classify_vram(24576), "30b-class-quants")
        self.assertEqual(classify_vram(0), "unknown")

    def test_standard_nvidia_query(self):
        from unittest.mock import patch
        import subprocess
        from gpu_inventory.core import nvidia_smi_report
        def run(args, **kwargs):
            self.assertNotIn("cuda_version", args[1])
            return subprocess.CompletedProcess(args, 0, "index, name, memory.total [MiB], memory.used [MiB], driver_version\n0, GPU, 8192 MiB, 10 MiB, 550.1\n", "")
        with patch("shutil.which", return_value="/mock/nvidia-smi"), patch("subprocess.run", side_effect=run):
            self.assertEqual(nvidia_smi_report()["gpus"][0]["vram_tier"], "7b-class-quants")

if __name__ == "__main__":
    unittest.main()
