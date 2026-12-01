.PHONY: install dev index api ui test lint docker

install:
	pip install -e ".[all,dev]"

index:
	python -m legal_copilot.ingest.build_index

api:
	uvicorn legal_copilot.api.main:app --reload --port 8000

ui:
	streamlit run app/streamlit_app.py

test:
	pytest -q

lint:
	ruff check src tests app && ruff format --check src tests app

docker:
	docker build -t indian-legal-copilot . && docker run --rm -p 7860:7860 -e LLM_API_KEY indian-legal-copilot
