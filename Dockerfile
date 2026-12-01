# Works on Hugging Face Spaces (Docker SDK), Render, or any container host.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.cache/huggingface \
    PORT=7860

WORKDIR /app

# CPU-only torch keeps the image ~1 GB smaller.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[all]"

# Bake the models into the image so cold starts don't download them.
COPY config ./config
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('BAAI/bge-small-en-v1.5'); CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"

COPY data/index ./data/index
COPY data/mappings ./data/mappings
COPY app ./app

RUN useradd -m appuser && chown -R appuser /app
USER appuser

EXPOSE 7860
# Default: Streamlit UI. For the API instead:
#   docker run ... uvicorn legal_copilot.api.main:app --host 0.0.0.0 --port 7860
CMD ["sh", "-c", "streamlit run app/streamlit_app.py --server.port ${PORT} --server.address 0.0.0.0"]
