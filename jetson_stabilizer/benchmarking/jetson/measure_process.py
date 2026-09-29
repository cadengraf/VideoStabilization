"""Run one command and record its peak resident memory without GNU time."""

from __future__ import annotations

import argparse
import resource
import subprocess
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.command[:1] == ["--"]:
        args.command = args.command[1:]
    if not args.command:
        parser.error("a command is required after --")
    return args


def main() -> int:
    args = parse_args()
    completed = subprocess.run(args.command, check=False)
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        f"Maximum resident set size (kbytes): {round(usage.ru_maxrss)}\n"
        f"Exit status: {completed.returncode}\n",
        encoding="utf-8",
    )
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
