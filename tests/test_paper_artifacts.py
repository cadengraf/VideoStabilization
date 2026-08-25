import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "docs" / "paper"


class PaperArtifactTests(unittest.TestCase):
    def test_every_manuscript_citation_has_a_bibliography_entry(self):
        manuscript = (PAPER / "main.tex").read_text(encoding="utf-8")
        bibliography = (PAPER / "references.bib").read_text(encoding="utf-8")
        cited = {
            key.strip()
            for group in re.findall(r"\\cite\{([^}]+)\}", manuscript)
            for key in group.split(",")
        }
        available = set(re.findall(r"@[A-Za-z]+\{([^,]+),", bibliography))
        self.assertEqual(cited - available, set())
        self.assertGreaterEqual(len(available), 15)

    def test_manuscript_contains_completed_quality_and_system_results(self):
        manuscript = (PAPER / "main.tex").read_text(encoding="utf-8")
        self.assertIn("all 220 paired MotionStab", manuscript)
        self.assertIn("33.5 FPS with software encoding", manuscript)
        self.assertIn("official NNDVS baseline completes all 220", manuscript)
        self.assertNotIn("Final conclusions will be written", manuscript)
        self.assertNotIn("Insert Jetson latency", manuscript)
        self.assertNotIn("todoresult", manuscript)

    def test_generated_tables_use_authoritative_frozen_values(self):
        quality = (PAPER / "generated" / "table.tex").read_text(encoding="utf-8")
        systems = (PAPER / "generated" / "system_table.tex").read_text(
            encoding="utf-8"
        )
        self.assertIn("LF ratio", quality)
        self.assertIn(r"nano\_108 & 0.437 & 38.425", quality)
        self.assertIn(r"nndvs & 0.434 & 46.187", quality)
        self.assertNotIn("37.432", quality)
        self.assertIn(r"1280$\times$720 & encoded", systems)
        self.assertIn("33.53", systems)
        self.assertIn("20.10", systems)


if __name__ == "__main__":
    unittest.main()
