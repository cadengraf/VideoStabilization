PYTHON ?= python3
VENV := .venv
VENV_PYTHON := $(VENV)/bin/python
READY := $(VENV)/.ready

.PHONY: setup demo dataset dataset-deepstab views benchmark develop evaluate jetson webcam test paper-check check clean

setup: $(READY)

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

evaluate: setup
	$(VENV_PYTHON) -m jetson_stabilizer.benchmarking.study heldout

jetson: setup
	$(VENV_PYTHON) -m jetson_stabilizer.benchmarking.study jetson

webcam: setup
	$(VENV_PYTHON) webcam.py

test: setup
	$(VENV_PYTHON) -m unittest discover -s tests -v
	$(VENV_PYTHON) -m jetson_stabilizer.benchmarking.benchmark_synthetic --frames 240 --moving-foreground --check

paper-check: setup
	$(VENV_PYTHON) -m unittest discover -s tests -p 'test_paper_artifacts.py' -v

check: test
	shellcheck jetson_stabilizer/benchmarking/*.sh
	$(VENV_PYTHON) -m compileall -q main.py benchmark.py webcam.py dataset.py jetson_stabilizer

clean:
	rm -rf build dist outputs __pycache__ jetson_stabilizer/__pycache__ jetson_stabilizer/benchmarking/__pycache__ tests/__pycache__ *.egg-info
