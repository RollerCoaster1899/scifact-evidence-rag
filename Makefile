.PHONY: install dev lint format-check format type-check security quality pre-commit test coverage smoke reproduce clean help

help:
	@echo "Available targets:"
	@echo "  install      Install production dependencies"
	@echo "  dev          Install all dependencies including dev"
	@echo "  lint         Run ruff linter"
	@echo "  format-check Check formatting with ruff"
	@echo "  format       Format code with ruff"
	@echo "  type-check   Run mypy type checking"
	@echo "  security     Run bandit security scanner"
	@echo "  quality      Run all static checks (lint, format-check, type-check, security)"
	@echo "  test         Run all tests (unit + integration, not slow)"
	@echo "  coverage     Run tests with branch coverage"
	@echo "  smoke        Run smoke pipeline"
	@echo "  reproduce    Run full evaluation pipeline"
	@echo "  clean        Remove generated artifacts and caches"

install:
	uv sync

dev:
	uv sync --extra dev

lint:
	uv run ruff check src/ tests/ scripts/

format-check:
	uv run ruff format --check src/ tests/ scripts/

format:
	uv run ruff format src/ tests/ scripts/

type-check:
	uv run mypy src/ scripts/

security:
	uv run bandit -r src/ -x tests
	uv run pip-audit

quality: lint format-check type-check security pre-commit

pre-commit:
	uv run pre-commit run --all-files

test:
	uv run python -m pytest tests/ -k "not slow"

coverage:
	uv run coverage erase
	uv run coverage run -m pytest tests/ -k "not slow"
	uv run coverage run --append scripts/reproduce.py --smoke
	uv run coverage report --fail-under=80

smoke:
	uv run python scripts/reproduce.py --smoke

reproduce:
	uv run python scripts/reproduce.py

clean:
	rm -rf reports/figures/*.png reports/tables/*.csv reports/metrics/*.json reports/final_report.md
	rm -rf reports/smoke
	rm -rf data/raw/scifact.zip data/interim/*.jsonl data/interim/*.tsv
	rm -rf __pycache__ */__pycache__ */*/__pycache__
	rm -rf .pytest_cache .ruff_cache .mypy_cache .coverage
	rm -rf *.egg-info dist build
	@echo "Cleaned generated artifacts and caches"
