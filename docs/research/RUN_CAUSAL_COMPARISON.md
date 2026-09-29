# Run the matched causal comparison

The new archive is `results/jetson-causal-bundle.tar.gz`. It is separate from
the completed legacy bundle; no old measurements are overwritten.

On the workstation:

```bash
scp results/jetson-causal-bundle.tar.gz astro@astro4:~/Documents/Github/VideoStabilization/
```

On the Jetson:

```bash
cd ~/Documents/Github/VideoStabilization &&
tar -xzf jetson-causal-bundle.tar.gz &&
sudo jetson_clocks &&
sudo jetson_clocks --show > jetson-clocks-show.txt

cd ~/Documents/Github/VideoStabilization/jetson_causal_bundle/source
nohup ../../.venv/bin/python -m jetson_stabilizer.benchmarking.jetson.causal_compare run \
  --bundle .. \
  --regular ../../jetson_legacy_bundle_v2/measurements/Regular/workloads/720p.mp4 \
  --quick-rotation ../../jetson_legacy_bundle_v2/measurements/QuickRotation/workloads/720p.mp4 \
  --clocks ../../jetson-clocks-show.txt \
  > ../run.log 2>&1 < /dev/null &
```

Keep the board powered on. No new soak is included. This runs selected,
deshake and identity, five repetitions per method/path/clip plus warmups.
The no-encode path and encoded path both use the same pipe and FFmpeg output
pipeline. `tail -f ../run.log` monitors progress without controlling the runner.

Check completion on Jetson:

```bash
python3 -c 'import json; print(json.load(open("../causal-measurements/run.json"))["status"])'
```

When it says complete, copy the whole bundle to the workstation:

```bash
scp -r astro@astro4:~/Documents/Github/VideoStabilization/jetson_causal_bundle /home/megrad/VIDSTAB/
```

On the workstation, from the repository root:

```bash
.venv/bin/python -m jetson_stabilizer.benchmarking.jetson.causal_compare analyze \
  --bundle /home/megrad/VIDSTAB/jetson_causal_bundle \
  --regular /home/megrad/VIDSTAB/jetson_legacy_bundle_v2/measurements/Regular/workloads/720p.mp4 \
  --quick-rotation /home/megrad/VIDSTAB/jetson_legacy_bundle_v2/measurements/QuickRotation/workloads/720p.mp4
```

Analysis verifies artifact and input hashes, produces `causal-analysis/systems.md`,
and independently evaluates the first encoded repetition of each method. Keep
all repetitions for systems statistics. The analysis refuses to overwrite an
existing analysis directory. Failed runs retain their logs and failed status;
do not delete measurements or change status to force analysis.
