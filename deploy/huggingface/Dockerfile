# Hugging Face Space (Docker SDK). Builds straight from the GitHub repo, so GitHub stays the
# single source of truth. Copy this file and README.md into the Space repository.
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 user
ENV HOME=/home/user HF_HOME=/home/user/.cache/huggingface PYTHONUNBUFFERED=1 PORT=7860
WORKDIR /home/user/app

RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# Re-clone whenever main changes (this file's content changes with every new commit).
ADD https://api.github.com/repos/Jigyashu789/indian-legal-copilot/git/refs/heads/main /tmp/ref.json
RUN git clone --depth 1 https://github.com/Jigyashu789/indian-legal-copilot . \
    && pip install --no-cache-dir ".[ml,llm,ui,pdf]"

# Bake the models into the image so cold starts don't download them.
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('BAAI/bge-small-en-v1.5'); CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"

RUN chown -R user:user /home/user
USER user
EXPOSE 7860
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.port", "7860", \
     "--server.address", "0.0.0.0", "--server.enableXsrfProtection", "false", \
     "--browser.gatherUsageStats", "false"]
