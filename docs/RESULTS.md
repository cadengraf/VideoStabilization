# Results and current decision

## Frozen reference method

The published MotionStab run contains all 220 paired videos. The default Nano
profile achieves a mean LF path ratio of 0.437, mean independent HF reduction
of 38.425%, mean linear FOV ratio near 0.926, and complete output coverage under
its fixed crop policy. The official NNDVS output reaches 46.187% HF reduction
under the same evaluator. The Orin Nano encoded 720p systems path measured 33.5
FPS in the frozen systems study.

QuickRotation remains the main failure category: the Nano profile averages
−3.978% HF reduction on its 44 videos. Diagnosis showed that the 1.08 fixed
crop magnifies residual translation by about 7.9 points, while the global
correction recovers only about 3.8 points.

## Risk-aware global controller

The new controller detects sustained intentional motion, excess output-path
acceleration, and crop pressure. It searches only scalar retentions of the
complete requested global Sim(2) warp, then rate-limits the selected retention.
Abstention therefore moves both correction and the fixed crop smoothly toward
identity. It cannot introduce perspective, shear, local mesh deformation, or
additional zoom. When disabled it is bit-exact with the reference method.

On all 44 MotionStab QuickRotation videos, the selected controller produced:

| Metric | Reference | Risk controller | Paired change |
|---|---:|---:|---:|
| LF path ratio ↑ | 0.514 | 0.514 | −0.00058 |
| HF reduction ↑ | −3.978% | −2.470% | +1.509 points |
| FOV ↑ | 0.926 | 0.947 | +0.02124 |
| Distortion ↑ | 0.964 | 0.966 | +0.00239 |
| Correlation ↑ | 0.974 | 0.977 | +0.00288 |

The HF gain has a 95% paired bootstrap interval of 1.061 to 1.975 points and is
significant after Holm correction. The LF change is statistically
indistinguishable from zero (paired p=0.85) and lies inside the 0.002 practical
non-inferiority margin. Synthetic stresses were unchanged except crop
saturation, which lost 0.045 shake-reduction points while retaining complete
valid-pixel coverage. The multi-objective development criteria pass.

## Held-out result and final submission gate

The controller and criteria were frozen before DeepStab inspection. On all 60
published DeepStab pairs, the frozen candidate improves LF path ratio by
0.00785 and reduces HF motion by 7.594%, with 0.951 FOV, 0.960 minimum
distortion, and 0.975 tile correlation. Every held-out gate passes. The external
two-pass libvidstab baseline reaches 76.728% HF reduction and is reported as a
noncausal quality reference.

`make final-quality` now performs the required frozen 220-video MotionStab run,
reruns the official NNDVS outputs through the final evaluator, and writes an
explicit category table. `make qualitative` selects and renders successes and
failures from those per-video metrics. Final Jetson and manuscript values are
accepted only from complete results with captured fixed-clock evidence; no
cross-content risk-overhead number is considered valid.
