import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from jetson_stabilizer.benchmarking.aggregate_jetson_results import (
    parse_max_rss_mb,
    parse_output_backend,
    parse_telemetry,
)


class JetsonTelemetryTests(unittest.TestCase):
    def test_parses_orin_total_power_and_temperatures(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tegrastats.log"
            path.write_text(
                "CPU@48.5C gpu@46.0C VDD_IN 2153mW/2200mW\n"
                "CPU@50.0C gpu@47.5C VDD_IN 2350mW/2250mW\n",
                encoding="utf-8",
            )
            power, temperatures = parse_telemetry(path)
        self.assertEqual(power, [2.153, 2.35])
        self.assertEqual(max(temperatures), 50.0)

    def test_parses_nano_total_power_and_maximum_rss(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            telemetry = root / "tegrastats.log"
            telemetry.write_text("POM_5V_IN 2920/2900 CPU@42.0C\n", encoding="utf-8")
            timing = root / "time.txt"
            timing.write_text(
                "Maximum resident set size (kbytes): 131072\n", encoding="utf-8"
            )
            power, _ = parse_telemetry(telemetry)
            rss = parse_max_rss_mb(timing)
        self.assertEqual(power, [2.92])
        self.assertEqual(rss, 128.0)

    def test_portable_process_measurement_records_peak_memory(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "time.txt"
            completed = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "jetson_stabilizer.benchmarking.measure_process",
                    "--output",
                    str(output),
                    "--",
                    sys.executable,
                    "-c",
                    "value = bytearray(1024 * 1024)",
                ],
                check=False,
            )
            rss = parse_max_rss_mb(output)
        self.assertEqual(completed.returncode, 0)
        self.assertIsNotNone(rss)
        self.assertGreater(rss, 1.0)

    def test_parses_recorded_output_backend(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.log"
            path.write_text(
                "Source 'input.mp4' via file\nOutput '/tmp/result.mp4' via opencv-mp4v\n",
                encoding="utf-8",
            )
            backend = parse_output_backend(path)
        self.assertEqual(backend, "opencv-mp4v")


if __name__ == "__main__":
    unittest.main()
