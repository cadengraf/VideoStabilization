# Manuscript

`main.tex` is the build entry point, `sec/` contains the numbered manuscript
sections, `references.bib` is the bibliography, and `generated/` contains the
frozen tables and figures consumed by the manuscript.

Run `make final-quality` and `make qualitative` on the desktop, then the two
fixed-clock Jetson commands documented in the root README. Copy those Jetson
result directories below `results/` and run `make paper`; it validates every
source artifact, stages the generated tables, runs the paper checks, and invokes
`latexmk`. The PDF is written to `docs/paper/main.pdf`.
