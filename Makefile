.PHONY: sync test test-unit test-integration ingest stats run-api run-ui

sync:
	uv sync

test:
	uv run pytest -v

test-unit:
	uv run pytest tests/unit -v

test-integration:
	uv run pytest tests/integration -v

ingest:
	uv run traditional-rag ingest

stats:
	uv run traditional-rag stats

run-api:
	uv run traditional-rag serve-api --host 0.0.0.0 --port 8000

run-ui:
	uv run traditional-rag serve-ui --port 8501

