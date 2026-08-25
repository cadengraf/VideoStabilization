# Public datasets

Dataset files are ignored by Git and retain their authors' terms.

## MotionStab development data

```bash
make dataset
```

This downloads the official NNDVS MotionStab release and validates 220 paired
stable/unstable videos across Crowd, Parallax, QuickRotation, Regular, and
Zooming. A manually extracted copy may be placed in `datasets/MotionStab/`.

- Source: https://github.com/liuzhen03/NNDVS
- Archive folder: https://drive.google.com/drive/folders/1zKK6Ffp8TKbMptx4kyCuHNPr3JBQND5R

## DeepStab held-out data

```bash
make dataset-deepstab
```

This downloads the authors' official DeepStab archive, supports resuming an
interrupted download, validates exactly 60 synchronized pairs, and writes
`datasets/DeepStab/manifest.csv`. The active method may not inspect DeepStab
until its MotionStab development gate passes.

- Source code and dataset notice: https://github.com/cxjyxxme/deep-online-video-stabilization

NUS was consumed by a previous rejected test and is intentionally absent from
the active pipeline. It must not be used to tune another candidate.
