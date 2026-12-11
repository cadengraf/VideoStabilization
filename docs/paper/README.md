# Manuscript and submission

`main.tex` builds the draft for the Journal of Real-Time Image Processing in its linked `svjour3` two-column class. Sections are in `sec/`; the existing figures, tables, and provenance records are in `generated/`. Run from the repository root:

```bash
make paper
pdfinfo docs/paper/main.pdf | grep Pages
```

`make paper` checks the saved asset hashes and compiles the existing manuscript. It does not rerun experiments or claim that the reorganized current source is byte-identical to the frozen study implementation. The current draft is 11 pages after adding LSstab; check the page count again after final editing. The journal limit is 12 double-column pages including references and bio.

## Remaining submission work

1. Watch the full synchronized videos at normal speed and record observations in `results/visual_comparisons/PLAYBACK_REVIEW_TEMPLATE.md`. Sampled frames cannot establish temporal wobble or perceptual preference; update qualitative claims after playback.
2. Replace the author, affiliation, email, funding, contribution, conflict, and archive placeholders in `main.tex`, `sec/10_declarations.tex`, and `COVER_LETTER_DRAFT.md` with approved information. All authors should review the final manuscript and declarations, including the AI-assisted writing disclosure.
3. Verify result claims against saved source, inspect the compiled PDF and citations, confirm the page limit, and complete the cover letter. Keep the two-clip comparison's scope and the QuickRotation failure explicit.
4. Stage editable upload files with `.venv/bin/python docs/paper/package_submission.py /tmp/jetsonstab-submission`, then run `latexmk -pdf -halt-on-error main.tex` in that new directory. The packager refuses existing destinations and unresolved author placeholders; `--draft` permits a local layout check.

The matched causal benchmark is already complete. To verify its frozen source and measurement hashes and restage its table from the saved 60 trials, without rerunning measurements:

```bash
.venv/bin/python docs/paper/update_causal_run.py /home/megrad/VIDSTAB/jetson_causal_bundle_v2
```

This checks 55 source and 326 measurement hashes, then writes `generated/causal_system_table.tex` and `generated/causal_run_provenance.json`. Other generated assets carry separate historical provenance. The two-clip comparison is descriptive, not a new held-out quality experiment. `make paper-refresh` asks the historical development gate to regenerate assets. That gate currently rejects the later failed coherence candidate, so use the saved, hash-checked assets for this manuscript unless a new study is deliberately frozen.
