# Results and current decision

## Visual comparisons

| External method | Same-video output quality | Matched Jetson speed/power | Scope |
|---|---|---|---|
| NNDVS | 220 MotionStab videos | No | Causal learned method; official outputs |
| libvidstab | 60 DeepStab videos | No | Offline two-pass reference |
| FFmpeg `deshake` | Regular and QuickRotation | Yes, five trials per condition | Causal CPU filter; two development clips |
| RidgeRun / custom VPI | No | No | No runnable implementation or saved outputs here |

![Matched Jetson comparison of throughput, shake reduction, sampled memory, and power](figures/matched_jetson.png)

![Corresponding frames from the first encoded Jetson outputs](figures/border_examples.png)

The matched Jetson case study uses two 720p development clips. The frame examples are illustrative only; retained original source area has not been measured consistently across these methods. Scale-based FOV is therefore omitted from the corrected cross-method figures. The panel uses sampled process-tree RSS, which can miss brief peaks and double-count shared pages. Across five encoded whole-worker trials, JetsonStab averages 40.12 and 39.27 FPS versus FFmpeg `deshake` at 14.01 and 10.17 FPS. On the first encoded outputs, independent high-frequency reduction is 63.81% versus 28.51% for Regular. Both methods worsen QuickRotation: JetsonStab scores −4.35% and `deshake` scores −1.76%. JetsonStab also retains less field of view and draws about 1 W more board power in this run. The throughput comparison is not a per-frame deadline guarantee, and `deshake` mirrors border pixels.

![MotionStab quality by category with paired per-video differences](figures/motionstab_categories.png)

![Direct paired quality comparison: each point is the same video through two methods](figures/paired_quality.png)

Each point pairs outputs from the same video and independent evaluator. MotionStab informed method development, so these are in-distribution comparisons rather than an untouched independent test. The category figure reports means and the complete paired distribution, including the fraction of videos on which JetsonStab wins. JetsonStab has higher shake reduction than NNDVS on 39 of 220 MotionStab videos, including 20 of 32 Zooming clips and none of 44 QuickRotation clips (mean paired NNDVS advantage 7.43 points, 95% bootstrap interval 6.10–8.79). Offline libvidstab has higher shake reduction on all 60 DeepStab videos (mean paired advantage 69.13 points, interval 66.30–71.78). The source file hashes and exact values are in `docs/paper/generated/paired_quality_provenance.json`. These are quality comparisons, not matched Jetson speed measurements. Full-speed three-panel examples were selected by the median paired gap: [MotionStab Regular](../../results/outputs/comparison/motionstab_median_gap.mp4), [DeepStab](../../results/outputs/comparison/deepstab_median_gap.mp4), and a median [MotionStab JetsonStab win](../../results/outputs/comparison/motionstab_jetsonstab_win.mp4). The selection rule and source video hashes are in [`results/outputs/comparison/paired_video_selection.json`](../../results/outputs/comparison/paired_video_selection.json).

![MotionStab and DeepStab quality context](figures/broader_quality.png)

The broader quality results use separate datasets and protocols. NNDVS official outputs outperform JetsonStab on mean MotionStab shake reduction (46.2% versus 38.8%). Offline two-pass libvidstab outperforms it on DeepStab (76.7% versus 7.6%). These bars do not claim NNDVS or libvidstab ran at matched Jetson throughput.

Full-speed synchronized videos place unstabilized, JetsonStab, and `deshake` side by side: [Regular](../../results/outputs/comparison/regular_side_by_side.mp4) and [QuickRotation](../../results/outputs/comparison/quickrotation_side_by_side.mp4). These local outputs are ignored by Git; regenerate all visuals from the saved bundle with:

```bash
.venv/bin/python -m jetson_stabilizer.benchmarking.figures.visualize_comparisons --bundle /home/megrad/VIDSTAB/jetson_causal_bundle_v2 --paired-videos
```

To rebuild just the corrected graphs and frame examples, run `.venv/bin/python -m jetson_stabilizer.benchmarking.figures.visualize_results`. Their source hashes, category values, and figure hashes are in [`figures/corrected_figures_provenance.json`](figures/corrected_figures_provenance.json). The script checks the saved matched-run manifest, causal quality CSVs, and encoded videos against recorded hashes. It does not rerun measurements. Watch the full videos at normal speed before using qualitative claims in a submission.

### Jetson-specific methods not yet measured

The legacy [RidgeRun GstNvStabilize](https://developer.ridgerun.com/wiki/index.php/GStreamer_Video_Stabilizer_for_NVIDIA_Jetson_Boards/Getting_Started/Evaluating_GstNvStabilize) targets JetPack 4.x and earlier. RidgeRun directs newer JetPack users to its [Video Stabilization Library](https://developer.ridgerun.com/wiki/index.php/RidgeRun_Video_Stabilization_Library/Getting_Started/Supported_Platforms_and_Backends), which supports Orin and has CPU/CUDA/OpenCL backends. [NVIDIA VPI](https://docs.nvidia.com/vpi/samples.html) provides accelerated vision components for a custom pipeline. None of these has a matched output and hardware trace in this repository, so they have no numerical bar here.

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
