import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from jetson_stabilizer.workflows import find_input_video, selected_profile


class WorkflowTests(unittest.TestCase):
    def test_prefers_canonical_input_name(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "another.mov").touch()
            expected = root / "input.mp4"
            expected.touch()
            with patch.dict(os.environ, {"JETSONSTAB_VIDEO": ""}):
                self.assertEqual(find_input_video(root), expected.resolve())

    def test_uses_first_supported_video(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            expected = root / "a.mkv"
            expected.touch()
            (root / "b.mp4").touch()
            (root / "notes.txt").touch()
            with patch.dict(os.environ, {"JETSONSTAB_VIDEO": ""}):
                self.assertEqual(find_input_video(root), expected.resolve())

    def test_profile_override_is_validated(self):
        with patch.dict(os.environ, {"JETSONSTAB_PROFILE": "balanced"}):
            name, config = selected_profile()
        self.assertEqual(name, "balanced")
        self.assertEqual(config.name, "jetson_balanced.yaml")


if __name__ == "__main__":
    unittest.main()
