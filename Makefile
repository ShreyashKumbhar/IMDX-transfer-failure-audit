.PHONY: run predict test api docker drift benchmark

# Auto-detect local virtualenv Python across Windows and POSIX, falling back to system python
ifneq ($(wildcard .venv/Scripts/python.exe),)
    PYTHON := .venv/Scripts/python.exe
else ifneq ($(wildcard .venv/bin/python),)
    PYTHON := .venv/bin/python
else ifeq ($(OS),Windows_NT)
    PYTHON := python
else
    PYTHON := $(shell command -v python 2>/dev/null || command -v python3 2>/dev/null || echo python)
endif

run:
	$(PYTHON) -m src.train

predict:
	$(PYTHON) -m scripts.predict --input "$(INPUT)" --output "$(OUTPUT)"

test:
	$(PYTHON) -m pytest -v tests/

api:
	$(PYTHON) -m uvicorn app.main:app --host 0.0.0.0 --port 8000

drift:
	$(PYTHON) -m src.drift_report

benchmark:
	$(PYTHON) -m scripts.benchmark

docker:
	docker build -t imdx-failure-prediction:latest .
