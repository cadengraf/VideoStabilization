# TinyStab paper baseline

This directory is retained only to reproduce the neural baseline in the
JetsonStab paper evaluation. It is not the recommended stabilizer.

The evaluated artifact is:

- inference: `main.py`
- weights: `checkpoints/tinystab_real_motion_v6_mixed_data.pt`

The paper runner invokes it through `tools/render_manifest.py`. JetsonStab's
classical causal path is both the deployment target and the stronger benchmarked
method. TinyStab training experiments and older checkpoints are historical
artifacts and are not part of the supported workflow.
