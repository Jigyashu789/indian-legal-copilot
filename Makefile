.PHONY: install index api ui mcp local test lint docker eval eval-compare eval-ablation dataset

install:
	pip install -e ".[all,dev]"

index:
	python -m legal_copilot.ingest.build_index

api:
	uvicorn legal_copilot.api.main:app --reload --port 8000

ui:
	streamlit run app/streamlit_app.py

mcp:
	python -m legal_copilot.mcp_server

# Fully local: no data leaves your machine (needs Ollama running with the model pulled).
local:
	LC_LLM__BASE_URL=http://localhost:11434/v1 LC_LLM__MODEL=llama3.1:8b LLM_API_KEY=ollama \
		streamlit run app/streamlit_app.py

dataset:
	python -m legal_copilot.eval.generate --n-semantic 100 --n-direct 25

eval:
	python -m legal_copilot.eval.runner --mode retrieval --fail-under config/eval_thresholds.yaml

eval-compare:
	python -m legal_copilot.eval.runner --mode compare --judge

eval-ablation:
	python -m legal_copilot.eval.runner --mode ablation

test:
	pytest -q

lint:
	ruff check src tests app && ruff format --check src tests app

docker:
	docker build -t indian-legal-copilot . && docker run --rm -p 7860:7860 -e LLM_API_KEY indian-legal-copilot
