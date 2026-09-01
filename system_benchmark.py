"""Compatibility launcher for the Jetson system benchmark."""

from jetson_stabilizer.benchmarking.system_benchmark import main


if __name__ == "__main__":
    raise SystemExit(main())
