.PHONY: install install-llm lint test run bench train-lora

install:
	uv sync --extra dev

install-llm:
	uv sync --extra local-llm --extra dev

lint:
	uv run ruff check src tests

test:
	uv run pytest -v

run:
	uv run uvicorn proofagent.api.app:create_app --factory --host 127.0.0.1 --port 8000

bench:
	uv run proofagent-bench --output-json data/eval/m5_benchmark.json --output-md data/eval/m5_benchmark.md

train-lora:
	uv run proofagent-train-lora --epochs 4 --report-json data/eval/lora_benchmark.json
