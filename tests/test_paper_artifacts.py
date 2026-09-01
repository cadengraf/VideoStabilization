import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "docs" / "paper"


def manuscript_text() -> str:
    sources = [PAPER / "main.tex", *sorted((PAPER / "sec").glob("*.tex"))]
    return "\n".join(path.read_text(encoding="utf-8") for path in sources)


class PaperArtifactTests(unittest.TestCase):
    def test_every_manuscript_citation_has_a_bibliography_entry(self):
        manuscript = manuscript_text()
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
        manuscript = manuscript_text()
        self.assertIn(r"all \MotionVideos{} paired MotionStab", manuscript)
        self.assertIn("generated/deepstab_table.tex", manuscript)
        self.assertIn("generated/risk_overhead_table.tex", manuscript)
        self.assertIn("generated/qualitative_overview.jpg", manuscript)
        self.assertIn("official NNDVS baseline completes all 220", manuscript)
        self.assertNotIn("results are not yet reported", manuscript)
        self.assertNotIn("Final conclusions will be written", manuscript)
        self.assertNotIn("Insert Jetson latency", manuscript)
        self.assertNotIn("todoresult", manuscript)

    def test_final_generated_assets_have_recorded_provenance(self):
        provenance = PAPER / "generated" / "final_provenance.json"
        if not provenance.is_file():
            self.skipTest("final benchmarks have not staged manuscript assets yet")
        required = (
            "final_numbers.tex",
            "motionstab_table.tex",
            "motionstab_category_table.tex",
            "deepstab_table.tex",
            "system_table.tex",
            "risk_overhead_table.tex",
            "qualitative_table.tex",
            "qualitative_overview.jpg",
        )
        for filename in required:
            self.assertTrue((PAPER / "generated" / filename).is_file(), filename)


if __name__ == "__main__":
    unittest.main()
