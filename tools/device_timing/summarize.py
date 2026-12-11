#!/usr/bin/env python3
"""Markdown table from profile_timing JSON lines (median over repeats)."""
import json
import sys
from collections import defaultdict
from statistics import median

rows = [json.loads(line) for line in open(sys.argv[1]) if line.startswith("{")]
groups = defaultdict(list)
for r in rows:
    groups[(r["size"], r.get("pinning", "none"), r["profile"])].append(r)
first = rows[0] if rows else {}
print(f"# Device timing: {first.get('node', '?')} ({first.get('machine', '?')}, OpenCV {first.get('opencv', '?')})\n")
print("Compute only (decode excluded); median over repeats. 30 fps needs <= 33.3 ms.\n")
print("| Size | Cores | Profile | Median ms | p95 ms | fps | Motion ms | Warp ms | >= 30 fps |")
print("|---|---|---|---:|---:|---:|---:|---:|---|")
for (size, pin, profile), g in sorted(groups.items()):
    med = median(r["median_ms"] for r in g)
    p95 = median(r["p95_ms"] for r in g)
    print(f"| {size} | {'1 core' if pin == 'core0' else 'all'} | {profile} | {med:.2f} | {p95:.2f} | "
          f"{1000 / med:.0f} | {median(r['motion_median_ms'] for r in g):.2f} | "
          f"{median(r['warp_median_ms'] for r in g):.2f} | {'yes' if p95 <= 33.3 else 'NO'} |")
