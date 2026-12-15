# Example clips

Two short shaky clips so the quick start works right after cloning:

```bash
jetsonstab examples/running.mp4 --profile instantstab
jetsonstab examples/regular.mp4 --profile all
```

| File | Source |
|---|---|
| `regular.mp4` | NUS dataset, Regular category, first 10 s |
| `running.mp4` | NUS dataset, Running category, first 10 s |

The clips were not chosen for looking good. Each is the clip with the median InstantStab shake reduction in its
category of the README benchmark (rule declared in
[configs/experiments/benchmark_readme_nus.yaml](../configs/experiments/benchmark_readme_nus.yaml); clip ids in
`results/readme_nus_20261214/selection.json`, rebuilt by `make readme-media`).

## Attribution

The clips come from the NUS video stabilization dataset, redistributed under the Apache License 2.0 by the
[ModelScope mirror](https://www.modelscope.cn/datasets/zcmaas/NUS_video-stabilization). They were trimmed and
re-encoded to H.264. Original dataset: <http://liushuaicheng.org/SIGGRAPH2013/database.html>.

```bibtex
@article{BundledPaths2013,
  author  = {Shuaicheng Liu and Lu Yuan and Ping Tan and Jian Sun},
  title   = {Bundled Camera Paths for Video Stabilization},
  journal = {ACM Transactions on Graphics (Proceedings of SIGGRAPH 2013)},
  volume  = {32},
  number  = {4},
  year    = {2013}
}
```
