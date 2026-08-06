# Public benchmark datasets

Run this once:

```bash
python3 dataset.py
```

It downloads the official MotionStab dataset released with the ICCV 2023 NNDVS
paper. MotionStab contains paired stable and unstable videos in Regular,
QuickRotation, Crowd, Parallax, and Zooming categories. The command extracts the
official ZIP automatically, verifies all 220 video pairs, and removes the ZIP
only after validation succeeds.

Official source: https://github.com/liuzhen03/NNDVS

If Google Drive cannot be downloaded from the command line, download the folder
manually and extract it as `datasets/MotionStab/`:

https://drive.google.com/drive/folders/1zKK6Ffp8TKbMptx4kyCuHNPr3JBQND5R

Dataset files are ignored by Git and retain the original authors' terms.

## Compare official outputs from another paper

Place complete official outputs in this layout:

```text
datasets/baselines/METHOD/provenance.json
datasets/baselines/METHOD/Crowd/0.mp4
datasets/baselines/METHOD/Crowd/1.mp4
datasets/baselines/METHOD/Regular/0.mp4
...
```

The directory must contain one output for every manifest ID. The provenance file
must identify exactly what was evaluated:

```json
{
  "paper": "Full paper title",
  "source": "https://official-code-or-project-page",
  "version": "commit, release, or checkpoint hash"
}
```

`python3 benchmark.py` detects these directories automatically and evaluates
their videos beside JetsonStab with the identical registration and statistics
pipeline. Do not place numbers copied from a paper here; use actual official
output videos.
