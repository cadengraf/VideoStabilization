# Papers closest to JetsonStab

The review should explain the motion model, use of future frames, smoothing,
rendering/crop policy, and measured hardware for each method. A shared word such
as "online" does not establish the same buffering or timing boundary.

| Paper | Relevant design | Relationship to this repository | Evidence here |
|---|---|---|---|
| [Ke et al., LSstab, JVCIR 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10501110/) | Global translation/rotation/uniform-scale motion, parallel AC-RANSAC, recursive least-squares path smoothing | Closest classical algorithmic comparison. Uses SURF/FLANN and GPU robust fitting; JetsonStab uses grid Shi–Tomasi/LK and CPU estimation. Both must balance lag and shake. | Literature comparison only; no matched outputs or Jetson measurement. |
| [Liu et al., MeshFlow, ECCV 2016](https://www.microsoft.com/en-us/research/publication/meshflow-minimum-latency-online-video-stabilization/) | Sparse mesh motion with adaptive smoothing from past motion; paper describes one-frame latency | Explains the extra spatial freedom a global similarity warp lacks. The repo's rejected mesh candidate is not a reproduction of MeshFlow. | Literature comparison only. |
| [Zhang et al., NNDVS, ICCV 2023](https://openaccess.thecvf.com/content/ICCV2023/html/Zhang_Minimum_Latency_Deep_Online_Video_Stabilization_ICCV_2023_paper.html) | Learned motion estimation and online path optimization using past history | Direct online quality comparison; compute, model dependencies, and output borders differ from JetsonStab. | Official outputs on 220 MotionStab videos through the same independent evaluator; no matched Jetson speed. |
| [Liu et al., LightStab, CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Liu_No_Labels_No_Look-Ahead_Unsupervised_Online_Video_Stabilization_with_Classical_CVPR_2026_paper.pdf) | Classical priors, unsupervised motion propagation, dynamic online smoothing without look-ahead | Closest recent hybrid competitor to the causal deployment claim. JetsonStab's selected method avoids a runtime neural model. | Cited; not yet measured. `results/lightstab-comparison/` contains identity, JetsonStab and NNDVS, not LightStab results. |
| [Çığla, partial-block phase correlation, CVPR Workshops 2024](https://openaccess.thecvf.com/content/CVPR2024W/EVW/html/Cigla_Efficient_Video_Stabilization_via_Partial_Block_Phase_Correlation_on_Edge_CVPRW_2024_paper.html) | Reliable sub-block selection and phase correlation on an edge GPU | Direct edge-compute context, targeting mainly horizontal/vertical surveillance vibration. JetsonStab also estimates rotation and uses phase correlation as fallback. | Literature comparison only; different device/workload boundaries prevent a direct FPS claim. |

The related-work narrative follows classical causal estimation and smoothing,
then learned online methods, then edge deployment. The contribution to test is
the quality/content/latency trade-off of the complete constrained CPU pipeline.
Using familiar ingredients is not by itself a novel method. Claims about the
risk controller require its own controlled ablation; claims about the default
foreground guard require guard-enabled evidence.

For quantitative comparisons, score all available outputs with a frozen
evaluator on identical videos. Published C/D/S numbers cannot be substituted
for output evaluation when datasets, homography estimators, FFT definitions,
or crop conventions differ. Extra HF, acceleration and source-coverage measures
must be named as repository diagnostics with their definitions.
