.PHONY: install lint test train clean

install:
	python -m pip install -e ".[dev]"

lint:
	python -m ruff check src tests

test:
	python -m pytest --cov=fraud_detection --cov-report=term-missing --cov-fail-under=80

train:
	python -m fraud_detection.train --data data/raw/creditcard.csv --output artifacts

clean:
	rm -rf .pytest_cache .ruff_cache htmlcov artifacts/*
