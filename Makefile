PYTHON := python3
VENV := .venv
ACTIVATE := . $(VENV)/bin/activate

.PHONY: demo setup train simulate dashboard test lint format coverage load precommit clean

demo:
	PYTHONPATH=src $(ACTIVATE) && python scripts/run_demo.py

setup:
	$(PYTHON) -m venv $(VENV)
	$(ACTIVATE) && python -m pip install --upgrade pip setuptools wheel
	$(ACTIVATE) && python -m pip install -r requirements.txt
	@printf 'Setup complete. Run: PYTHONPATH=src .venv/bin/python -m fraud.config --print\n'

train:
	@if [ ! -f scripts/run_pipeline.py ]; then echo 'Phase 2+ required: scripts/run_pipeline.py is not available yet.'; exit 2; fi
	PYTHONPATH=src $(ACTIVATE) && python scripts/run_pipeline.py

simulate:
	@if [ ! -f scripts/run_simulation.py ]; then echo 'Phase 6+ required: scripts/run_simulation.py is not available yet.'; exit 2; fi
	PYTHONPATH=src $(ACTIVATE) && python scripts/run_simulation.py

dashboard:
	@if [ ! -f dashboard/app.py ]; then echo 'Phase 8 required: dashboard/app.py is not available yet.'; exit 2; fi
	PYTHONPATH=src $(ACTIVATE) && streamlit run dashboard/app.py

test:
	PYTHONPATH=src $(ACTIVATE) && pytest -q

coverage:
	PYTHONPATH=src $(ACTIVATE) && pytest -q --cov=src/fraud --cov-report=term-missing --cov-report=html

load:
	PYTHONPATH=src $(ACTIVATE) && pytest -q tests/test_load.py -s

precommit:
	$(ACTIVATE) && pre-commit install
	$(ACTIVATE) && pre-commit run --all-files

lint:
	PYTHONPATH=src $(ACTIVATE) && ruff check src scripts tests
	PYTHONPATH=src $(ACTIVATE) && black --check src scripts tests

format:
	PYTHONPATH=src $(ACTIVATE) && ruff check --fix src scripts tests
	PYTHONPATH=src $(ACTIVATE) && black src scripts tests

clean:
	rm -rf $(VENV) .pytest_cache .ruff_cache __pycache__ src/**/__pycache__ tests/__pycache__
