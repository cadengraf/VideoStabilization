import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from jetson_stabilizer.quick import available_profiles, stabilize_file


def shaky_video(path: Path, frames: int = 40) -> None:
    rng = np.random.default_rng(0)
    scene = rng.integers(0, 255, (400, 560, 3), dtype=np.uint8)
    scene = cv2.GaussianBlur(scene, (0, 0), 3)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (320, 240))
    for index in range(frames):
        dx, dy = rng.normal(0, 4, 2)
        x, y = int(100 + index + dx), int(80 + dy)
        writer.write(np.ascontiguousarray(scene[y:y + 240, x:x + 320]))
    writer.release()


def frame_count(path: Path) -> int:
    capture = cv2.VideoCapture(str(path))
    count = 0
    while capture.read()[0]:
        count += 1
    capture.release()
    return count


class QuickCliTests(unittest.TestCase):
    def test_profiles_listed_with_default_first(self):
        names = available_profiles()
        self.assertEqual(names[0], "instantstab")
        self.assertIn("jetson", names)

    def test_instantstab_is_the_default_everywhere(self):
        from jetson_stabilizer.api import load_profile
        from jetson_stabilizer.config import DEFAULT_PROFILE, config_dict, profile_path

        self.assertEqual(DEFAULT_PROFILE, "instantstab")
        self.assertEqual(profile_path(), profile_path("instantstab"))
        self.assertEqual(config_dict(load_profile()), config_dict(load_profile("instantstab")))

    def test_root_config_runs_pure_instantstab(self):
        """config.yaml may only choose the source and outputs; it must not override InstantStab's settings."""
        from jetson_stabilizer.api import load_profile
        from jetson_stabilizer.config import config_dict
        from jetson_stabilizer.workflows import load_application_config

        _, app = load_application_config(Path(__file__).resolve().parents[1] / "config.yaml")
        ours, reference = config_dict(app), config_dict(load_profile("instantstab"))
        for section in ours:
            if section not in ("capture", "runtime"):
                self.assertEqual(ours[section], reference[section], section)

    def test_old_profile_name_still_works(self):
        from jetson_stabilizer.config import profile_path

        self.assertEqual(profile_path("zero_delay_wide"), profile_path("instantstab"))

    def test_every_output_has_every_frame_including_lookahead(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "clip.avi"
            shaky_video(source)
            summary = stabilize_file(source, ["jetson", "lookahead_100ms"], Path(tmp) / "out")
            for name in ("jetson", "lookahead_100ms"):
                self.assertEqual(frame_count(summary[name]["video"]), 40, name)
                self.assertEqual(frame_count(summary[name]["compare"]), 40, name)
            self.assertEqual(frame_count(summary["_grid"]["video"]), 40)

    def test_command_line_lists_profiles(self):
        output = subprocess.run(
            [sys.executable, "-m", "jetson_stabilizer", "--list-profiles"],
            check=True, capture_output=True, text=True,
        ).stdout.split()
        self.assertEqual(output, available_profiles())


if __name__ == "__main__":
    unittest.main()
