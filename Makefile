PYTHON ?= python3
VENV := .venv
VENV_PYTHON := $(VENV)/bin/python
READY := $(VENV)/.ready
XFEAT_FLOW ?= ../xfeat-flow

.PHONY: setup hybrid-setup demo dataset dataset-deepstab views benchmark develop hybrid-pareto evaluate final-quality qualitative jetson jetson-risk-ablation test paper-assets paper paper-check check clean

setup: $(READY)

hybrid-setup: setup
	@test -f "$(XFEAT_FLOW)/pyproject.toml" || { echo "xfeat-flow not found at $(XFEAT_FLOW). Set XFEAT_FLOW=/path/to/xfeat-flow." >&2; exit 2; }
	@if [ "$$(uname -m)" = "x86_64" ]; then $(VENV_PYTHON) -m pip install 'nvidia-cudnn-cu12>=9,<10'; fi
	XFEAT_FLOW_PYTHON_GPU=ON $(VENV_PYTHON) -m pip install "$(XFEAT_FLOW)"

$(READY): Makefile pyproject.toml requirements.txt
	$(PYTHON) -m venv --system-site-packages $(VENV)
	$(VENV_PYTHON) -m pip install --requirement requirements.txt
	@$(VENV_PYTHON) -c "import cv2, numpy, yaml; print('Ready: OpenCV', cv2.__version__)"
	@touch $(READY)

demo: setup
	$(VENV_PYTHON) main.py

dataset: setup
	$(VENV_PYTHON) dataset.py

dataset-deepstab: setup
	$(VENV_PYTHON) -m jetson_stabilizer.benchmarking.prepare_deepstab

views: dataset
	$(VENV_PYTHON) views.py

benchmark develop: dataset
	$(VENV_PYTHON) benchmark.py

hybrid-pareto: dataset
	$(VENV_PYTHON) -m jetson_stabilizer.benchmarking.hybrid_pareto

evaluate: setup
	$(VENV_PYTHON) -m jetson_stabilizer.benchmarking.study heldout

final-quality: dataset
	$(VENV_PYTHON) -m jetson_stabilizer.benchmarking.submission_quality

qualitative: setup
	$(VENV_PYTHON) -m jetson_stabilizer.benchmarking.submission_qualitative

jetson: setup
	$(VENV_PYTHON) -m jetson_stabilizer.benchmarking.study jetson

jetson-risk-ablation: setup
	$(VENV_PYTHON) -m jetson_stabilizer.benchmarking.system_benchmark --risk-ablation

test: setup
	$(VENV_PYTHON) -m unittest discover -s tests -v
	$(VENV_PYTHON) -m jetson_stabilizer.benchmarking.benchmark_synthetic --frames 240 --moving-foreground --check

paper-check: setup
	$(VENV_PYTHON) -m unittest discover -s tests -p 'test_paper_artifacts.py' -v

paper-assets: setup
	$(VENV_PYTHON) -m jetson_stabilizer.benchmarking.prepare_manuscript

paper: paper-assets paper-check
	@command -v latexmk >/dev/null || { echo "latexmk is required to compile the manuscript." >&2; exit 2; }
	cd docs/paper && latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex

check: test
	shellcheck jetson_stabilizer/benchmarking/*.sh
	$(VENV_PYTHON) -m compileall -q main.py benchmark.py dataset.py jetson_stabilizer

clean:
	rm -rf build dist __pycache__ jetson_stabilizer/__pycache__ jetson_stabilizer/benchmarking/__pycache__ tests/__pycache__ *.egg-info
	rm -rf docs/paper/generated/.matplotlib
	rm -f docs/paper/main.aux docs/paper/main.bbl docs/paper/main.blg docs/paper/main.fdb_latexmk docs/paper/main.fls docs/paper/main.log docs/paper/main.out
