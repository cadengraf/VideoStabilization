PYTHON ?= python3
VENV := .venv
VENV_PYTHON := $(VENV)/bin/python
READY := $(VENV)/.ready

.PHONY: setup dataset demo views benchmark benchmark-quick benchmark-system webcam test check clean

setup: $(READY)

$(READY): Makefile requirements.txt
	$(PYTHON) -m venv --system-site-packages $(VENV)
	$(VENV_PYTHON) -m pip install --requirement requirements.txt
	@$(VENV_PYTHON) -c "import cv2" >/dev/null 2>&1 || \
		$(VENV_PYTHON) -m pip install "opencv-python>=4.8"
	@$(VENV_PYTHON) -c "import cv2, numpy, yaml; print('Ready: Python environment and OpenCV', cv2.__version__)"
	@touch $(READY)
	@echo "Setup complete. Run 'make demo' or 'make benchmark-quick'."

demo: setup
	$(VENV_PYTHON) main.py

views: dataset
	$(VENV_PYTHON) views.py

dataset: setup
	$(VENV_PYTHON) dataset.py

benchmark: dataset
	$(VENV_PYTHON) benchmark.py

benchmark-quick: dataset
	JETSONSTAB_QUICK=1 REPEATS=1 MAX_FRAMES=300 SYNTHETIC_FRAMES=240 SOAK_MINUTES=0 \
		$(VENV_PYTHON) benchmark.py

benchmark-system: dataset
	$(VENV_PYTHON) system_benchmark.py

webcam: setup
	$(VENV_PYTHON) webcam.py

test: setup
	$(VENV_PYTHON) -m unittest discover -s tests -v
	$(VENV_PYTHON) -m jetson_stabilizer.benchmarking.benchmark_synthetic --frames 240 --moving-foreground --check

check: test
	shellcheck jetson_stabilizer/benchmarking/*.sh
	$(VENV_PYTHON) -m compileall -q main.py benchmark.py webcam.py dataset.py jetson_stabilizer

clean:
	rm -rf build dist outputs __pycache__ jetson_stabilizer/__pycache__ tests/__pycache__
