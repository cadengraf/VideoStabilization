# Deployment selection audit

Selected: `configs/hardware/jetson_risk_aware.yaml`, also shipped as
`jetson_stabilizer/profiles/jetson.yaml`. The root `config.yaml` shares its
motion, smoothing, crop, risk, foreground, and hybrid settings; capture and
output settings intentionally differ.

Use classical grid/LK tracking, legacy rotation/translation intent smoothing,
fixed crop with correction constraints, and the risk-aware correction guard.
Keep coherence and hybrid learned tracking disabled. This is the strongest
supported default among the compared development variants, not proof of a
globally optimal stabilizer or of superiority on every clip.

## Evidence reviewed

- The early risk experiment regressed:
  [comparison](../../results/risk_motionstab_development_20260825/comparison/table.md).
  It is superseded by the later risk configuration, not evidence that all
  risk correction should be removed.
- The later [44-video risk comparison](../../results/study/development/runs/dd2302a0afe8-167581bc02e3/comparison/table.md)
  reports HF reduction improving from −3.978 to −2.470, FOV from 0.926 to
  0.947, distortion from 0.964 to 0.966, and correlation from 0.974 to 0.977;
  LF path ratio rounds to 0.514 for both. These are comparisons within that
  run. Its recorded effective core settings match the selected profile.
- [Original coherence rejection](../../results/study/development/runs/1fc5ae680ddd-63d782020bc6/decision.json):
  stability delta −0.002858, HF gain +0.06025 points.
- [Bounded coherence comparison](../../results/study/development/runs/58100e581025-dd13fce69ca9/comparison/table.md):
  stability delta −0.002251, HF gain +0.01010 points, distortion delta
  −0.002314. All three fail the pre-existing thresholds. Its legacy arm
  reproduces the later risk version's aggregate quality values.
- Saved hybrid sweep tables under `results/hybrid_pareto/` (3bb691454e5b,
  5fa5b7663b29, fbae8b8ef5c1, 972a1b4d5830) provide no compelling replacement.
  For example, the 3bb691454e5b gated variants preserve identical quality
  while dropping measured workstation processing from about 221 to 200–203
  FPS. Other sweeps trade small metric changes for lower throughput and/or
  stability. These workstation rates are not Jetson performance claims.
  Historical variant videos were pruned; retained metrics are the evidence here.
- Older QuickRotation diagnosis and crop/intent experiment reports identify
  crop-limited correction as a frequent symptom. Symptom correlations and
  reports from different configurations do not establish a better replacement.
  Balanced and Orin profiles are hardware/quality alternatives, not established
  winners in the controlled comparisons above.

## Limits and safeguards

The real-video HF score remains negative even for the selected version.
Selection means the best supported tradeoff in these comparisons; it does not
mean every video benefits or that real-video jitter has been solved.

The public API and root app retain the existing live foreground guard.
The benchmark renderer explicitly disables it. Its quality is therefore not
established by these tables; use `Stabilizer(foreground_guard=False)` to select
the evaluated engine path. The audit does not infer that removing the live guard
would improve webcam behavior.

No held-out videos or held-out quality tables were used to select this version.
No new Jetson or held-out evaluation was run. The failed development decision
remains intact, and existing downstream gates remain in force. Historical
passes cannot certify the current source hashes.

Tests enforce agreement between the application and installed deployment
settings and ensure coherence/hybrid remain off and risk correction remains on.
The rejected bounded experiment stays in its separate development configuration.
Do not rerun parameter sweeps or promote it merely because it remains available.

## Run the selected version

```bash
.venv/bin/python main.py
```

This uses the existing source in `config.yaml`. For another application:

```python
from jetson_stabilizer import Stabilizer
stabilizer = Stabilizer()
# For the engine path used in the recorded quality comparison:
evaluated_engine = Stabilizer(foreground_guard=False)
```
