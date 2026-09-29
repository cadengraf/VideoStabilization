"""Stage a flat, editable LaTeX upload directory for journal submission."""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path


PAPER = Path(__file__).resolve().parent
PLACEHOLDERS = (
    "Anonymous Author(s)",
    "to be supplied",
    "Provide durable public",
    "Provide a durable public",
    "[final manuscript title]",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for flat sources")
    parser.add_argument(
        "--draft", action="store_true", help="allow incomplete author declarations for local compilation"
    )
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    if output.exists():
        raise SystemExit(f"Refusing to overwrite: {output}")
    sections = sorted((PAPER / "sec").glob("*.tex"))
    generated = [
        path for path in (PAPER / "generated").iterdir()
        if path.suffix in {".tex", ".pdf", ".jpg", ".png"}
    ]
    sources = [PAPER / "main.tex", *sections]
    if not args.draft:
        text = "\n".join(path.read_text(encoding="utf-8") for path in sources)
        if any(marker.lower() in text.lower() for marker in PLACEHOLDERS):
            raise SystemExit("Author/declaration placeholders remain; use --draft for local review")
    output.mkdir(parents=True)
    replacements = {}
    for path in sections + generated:
        prefix = "sec_" if path.parent.name == "sec" else "generated_"
        replacements[f"{path.parent.name}/{path.name}"] = prefix + path.name
    for source in sources:
        name = source.name if source.name == "main.tex" else "sec_" + source.name
        text = source.read_text(encoding="utf-8")
        for old, new in replacements.items():
            text = text.replace(old, new)
            if old.endswith(".tex"):
                text = text.replace(old[:-4] + "}", new[:-4] + "}")
        (output / name).write_text(text, encoding="utf-8")
    for source in generated:
        shutil.copyfile(source, output / replacements[f"generated/{source.name}"])
    for name in ("references.bib", "svjour3.cls", "svglov3.clo", "spmpsci.bst"):
        shutil.copyfile(PAPER / name, output / name)
    main = (output / "main.tex").read_text(encoding="utf-8")
    if re.search(r"(?:sec|generated)/", main):
        raise SystemExit("Unflattened path remains in main.tex")
    print(f"Staged {len(list(output.iterdir()))} flat source files in {output}")
    print("Compile with: cd", output, "&& latexmk -pdf -halt-on-error main.tex")


if __name__ == "__main__":
    main()
