.DEFAULT_GOAL := help

PYTHON ?= python3
VENV := .venv
VENV_PYTHON := $(VENV)/bin/python
READY := $(VENV)/.ready
XFEAT_FLOW ?= ../xfeat-flow
CONFIG ?= config.yaml
VIDEO ?= examples/running.mp4
PROFILE ?= instantstab
BENCHMARK_CONFIG ?= configs/hardware/benchmark.yaml
OBJECTIVE_OUTPUT ?= results/objective-validation
# Device for `make transfer` / `make device-run`; set once here or pass DEVICE=user@ip.
DEVICE ?= jetson@jetson.local

.PHONY: run benchmark-prepare benchmark-analyze study-develop paper-refresh help setup hybrid-setup dataset dataset-deepstab views benchmark develop hybrid-pareto evaluate final-quality qualitative jetson jetson-risk-ablation paper-assets paper paper-check check objective-check objective-evaluate clean transfer device-run test demo readme-media

setup: $(READY)

hybrid-setup: setup
	@test -f "$(XFEAT_FLOW)/pyproject.toml" || { echo "xfeat-flow not found at $(XFEAT_FLOW). Set XFEAT_FLOW=/path/to/xfeat-flow." >&2; exit 2; }
	@if [ "$$(uname -m)" = "x86_64" ]; then $(VENV_PYTHON) -m pip install 'nvidia-cudnn-cu12>=9,<10'; fi
	XFEAT_FLOW_PYTHON_GPU=ON $(VENV_PYTHON) -m pip install "$(XFEAT_FLOW)"

$(READY): Makefile pyproject.toml
	$(PYTHON) -m venv --system-site-packages $(VENV)
	$(VENV_PYTHON) -m pip install -e ".[datasets]"
	@# Jetson: JetPack's system OpenCV is used. Elsewhere install the pip wheel.
	@$(VENV_PYTHON) -c "import cv2" 2>/dev/null || $(VENV_PYTHON) -m pip install "opencv-python>=4.8"
	@$(VENV_PYTHON) -c "import cv2, numpy, yaml; print('Ready: OpenCV', cv2.__version__)"
	@touch $(READY)

demo: setup
	$(VENV)/bin/jetsonstab "$(VIDEO)" --profile "$(PROFILE)"

run: setup
	$(VENV_PYTHON) main.py --config "$(CONFIG)"

# Rebuild the README example animations and examples/ clips from the NUS benchmark run.
readme-media: setup
	$(VENV_PYTHON) tools/readme_media/build.py

dataset: setup
	$(VENV_PYTHON) -m jetson_stabilizer.datasets

dataset-deepstab: setup
	$(VENV_PYTHON) -m jetson_stabilizer.benchmarking.paper.prepare_deepstab

views: dataset
	$(VENV_PYTHON) -m jetson_stabilizer.benchmarking.figures.render_views

benchmark-prepare: setup
	$(VENV_PYTHON) benchmark.py prepare --config "$(BENCHMARK_CONFIG)"

benchmark: setup
	$(VENV_PYTHON) benchmark.py run --config "$(BENCHMARK_CONFIG)"

benchmark-analyze: setup
	$(VENV_PYTHON) benchmark.py analyze --config "$(BENCHMARK_CONFIG)"

study-develop develop: dataset
	$(VENV_PYTHON) -m jetson_stabilizer.benchmarking.paper.study develop

hybrid-pareto: dataset
	$(VENV_PYTHON) -m jetson_stabilizer.benchmarking.paper.hybrid_pareto

evaluate: setup
	$(VENV_PYTHON) -m jetson_stabilizer.benchmarking.paper.study heldout

final-quality: dataset
	$(VENV_PYTHON) -m jetson_stabilizer.benchmarking.paper.submission_quality

qualitative: setup
	$(VENV_PYTHON) -m jetson_stabilizer.benchmarking.paper.submission_qualitative

jetson: setup
	$(VENV_PYTHON) -m jetson_stabilizer.benchmarking.paper.study jetson

jetson-risk-ablation: setup
	$(VENV_PYTHON) -m jetson_stabilizer.benchmarking.jetson.system_benchmark --risk-ablation

paper-assets: setup
	$(VENV_PYTHON) -m jetson_stabilizer.benchmarking.paper.prepare_manuscript

paper-refresh: paper-assets

paper-check: setup
	$(VENV_PYTHON) docs/paper/check_assets.py

paper: paper-check
	@command -v latexmk >/dev/null || { echo "latexmk is required to compile the manuscript." >&2; exit 2; }
	cd docs/paper && latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex

test: setup
	$(VENV_PYTHON) -m pytest -q tests

check: setup
	$(VENV_PYTHON) -m compileall -q main.py benchmark.py jetson_stabilizer
	$(VENV_PYTHON) -m jetson_stabilizer.benchmarking.benchmark_synthetic --frames 120 --moving-foreground --check
	shellcheck jetson_stabilizer/benchmarking/jetson/*.sh

# Create-only output: choose a new OBJECTIVE_OUTPUT for each new run.
objective-evaluate: setup
	$(VENV_PYTHON) -m jetson_stabilizer.benchmarking.benchmark_objective --config "$(CONFIG)" --output "$(OBJECTIVE_OUTPUT)"

objective-check: setup
	$(VENV_PYTHON) -m jetson_stabilizer.benchmarking.benchmark_objective --config "$(CONFIG)" --output "$(OBJECTIVE_OUTPUT)" --check

transfer:
	tools/device_timing/device_timing.sh transfer $(DEVICE)

device-run:
	tools/device_timing/device_timing.sh run $(DEVICE)

clean:
	rm -rf build dist __pycache__ jetson_stabilizer/__pycache__ jetson_stabilizer/benchmarking/__pycache__ jetson_stabilizer/causal_global_stabilization/__pycache__ jetson_stabilizer/benchmarking/jetson/__pycache__ jetson_stabilizer/benchmarking/paper/__pycache__ jetson_stabilizer/benchmarking/figures/__pycache__ *.egg-info
	rm -rf docs/paper/generated/.matplotlib .pytest_cache tests/__pycache__
	rm -f docs/paper/main.aux docs/paper/main.bbl docs/paper/main.blg docs/paper/main.fdb_latexmk docs/paper/main.fls docs/paper/main.log docs/paper/main.out

help:
	@echo "Everyday"
	@echo "  make setup                              Create .venv and install the package"
	@echo "  make demo [VIDEO=...] [PROFILE=...]     Stabilize a video; writes outputs/ (PROFILE=all compares all)"
	@echo "  make run [CONFIG=config.yaml]           Live preview of the source set in config.yaml"
	@echo "  make test                               Run the unit tests"
	@echo "  make check                              Compile + synthetic check + shellcheck"
	@echo ""
	@echo "Devices (Jetson / Raspberry Pi)"
	@echo "  make transfer DEVICE=user@<ip>          Copy the stabilizer + test clips to the device"
	@echo "  make device-run DEVICE=user@<ip>        Time the profiles there and fetch results"
	@echo ""
	@echo "Benchmarks (settings: configs/hardware/benchmark.yaml, BENCHMARK_CONFIG=...)"
	@echo "  make benchmark-prepare | benchmark | benchmark-analyze"
	@echo "  make objective-evaluate | objective-check   (OBJECTIVE_OUTPUT=results/<new-run>)"
	@echo ""
	@echo "Paper"
	@echo "  make paper-check | paper"
	@echo "  make readme-media                       Rebuild README animations + examples/ clips"
	@echo ""
	@echo "  make clean                              Remove caches and build files"
