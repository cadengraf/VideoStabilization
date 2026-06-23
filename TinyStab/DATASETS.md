# TinyStab Training Data

TinyStab trains from ordinary video files. Put `.mp4`, `.mov`, `.avi`, or `.mkv`
files in:

```bash
TinyStab/train_videos/
```

Then run:

```bash
cd TinyStab
python train.py --config train_config.yaml
```

The first trainer uses synthetic shake. It samples real frames from your videos,
applies random affine motion, and trains the network to undo that motion. That
means the first useful dataset can be any collection of reasonably sharp videos,
especially outdoor scenes, drone hover footage, handheld walking footage, or
static-background camera shake.

## Best Sources

1. Record your own USB-camera or drone footage.
   This is the best data for Jetson deployment because it matches your lens,
   resolution, noise, blur, rolling shutter, and scene type.

   ```bash
   cd TinyStab
   python record_dataset.py --source 0 --seconds 20
   ```

2. DUT / NUS-style stabilization data.
   DUT is a deep video stabilization project that trains from unstable videos
   and tests on the NUS stabilization benchmark:
   https://github.com/Annbless/DUTCode

3. StableVQA / StableDB.
   StableDB contains many shaky user-generated videos with stability scores. It
   is useful as extra unpaired shaky video data:
   https://github.com/QMME/StableVQA

4. Any permissively licensed action-camera, drone, driving, or walking videos.
   For this synthetic-affine pretraining stage, the trainer only needs frames;
   it does not need ground-truth stabilization labels.

## Practical First Dataset

Start with 10-30 short clips from your own camera:

- 10 clips of mostly static background with hand shake.
- 10 clips with slow pan/tilt.
- 10 clips with drone/vehicle vibration if that is your target.

Avoid making the first dataset mostly moving people, cars, or water. The network
should learn camera motion first, not object motion.

After training, set `TinyStab/config.yaml`:

```yaml
weights: "checkpoints/tinystab.pt"
```
