# ⚖️ Indian Legal Copilot

**Grounded question answering over Indian criminal law and the Constitution.** It uses hybrid retrieval, gives every claim a citation that is checked against the retrieved text, maps old IPC/CrPC/Evidence Act section numbers to the new codes, and refuses instead of guessing when the evidence is weak.

> **Live demo:** _coming soon_ · **Status:** v0.1 (core pipeline). Evaluation harness in progress.

---

## Why this project

In July 2024 India replaced its three core criminal laws: the **IPC → Bharatiya Nyaya Sanhita (BNS)**, the **CrPC → Bharatiya Nagarik Suraksha Sanhita (BNSS)** and the **Evidence Act → Bharatiya Sakshya Adhiniyam (BSA)**. Lawyers, students and police still think in old section numbers ("IPC 420"), and generic chatbots often make up section numbers.

This copilot:

- **Resolves old section numbers.** "IPC 302 is now which section?" pins the mapped BNS section into the context and shows the mapping.
- **Cites everything.** Answers use keys like `[BNS s.103]`. Every citation is checked against the retrieved chunks, and made-up citations are dropped.
- **Refuses when unsure.** If the reranker's best score is below a threshold, or the model finds the context insufficient, the copilot declines instead of guessing.
- **Is corpus-pluggable.** Adding a jurisdiction (for example, the EU AI Act) means adding one YAML file. No code changes.

## Architecture

```mermaid
flowchart LR
    Q[Question] --> R[Query router<br/>regex refs + IPC→BNS map]
    Q --> B[BM25<br/>lexical]
    Q --> D[Dense<br/>bge-small embeddings]
    B --> F[Reciprocal Rank Fusion]
    D --> F
    F --> X[Cross-encoder rerank<br/>MiniLM]
    R -- pinned sections --> C[Context builder]
    X --> G{Best score ≥ threshold?}
    G -- no --> REF[Refuse]
    G -- yes --> C
    C --> L[LLM<br/>any OpenAI-compatible API]
    L --> V[Citation validator]
    V -- no valid citations --> REF
    V --> A[Answer + sources + latency]
```

| Stage | Choice | Why |
|---|---|---|
| Parsing | Section-aware chunker over India Code PDFs | One chunk = one citable section. Footnotes and the "Arrangement of Sections" table are filtered out. A coverage check compares parsed sections against the known count (BNS 358, BNSS 531, BSA 170). |
| Lexical search | BM25, implemented directly (~50 lines) | Exact legal terms ("dowry death", "cognizable") matter. |
| Dense search | `BAAI/bge-small-en-v1.5`, NumPy cosine | ~3k chunks: exact search takes <5 ms, so no vector DB is needed yet. |
| Fusion | Reciprocal Rank Fusion (k=60) | Merges rankings without calibrating scores. |
| Reranking | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Precision at the top of the context, plus a signal for refusing. |
| Generation | Any OpenAI-compatible endpoint (Groq, Gemini, Ollama) | Free tiers, no vendor lock-in. |
| Guardrails | Citation validation + strict mode + refusal | Measurable groundedness. |

## Results

_Filled in by the evaluation harness (stage 2): retrieval Recall@k / MRR, citation precision, faithfulness, refusal accuracy, p50/p95 latency, cost per query._

## Quickstart

```bash
git clone https://github.com/<you>/indian-legal-copilot && cd indian-legal-copilot
python -m venv .venv && source .venv/bin/activate
make install                      # pip install -e ".[all,dev]"
cp .env.example .env              # add a free Groq or Gemini key
```

**1. Get the statutes.** Download these PDFs from [India Code](https://www.indiacode.nic.in) and save them under `data/raw/india/` with these names:

| File | Act |
|---|---|
| `bns_2023.pdf` | Bharatiya Nyaya Sanhita, 2023 |
| `bnss_2023.pdf` | Bharatiya Nagarik Suraksha Sanhita, 2023 |
| `bsa_2023.pdf` | Bharatiya Sakshya Adhiniyam, 2023 |
| `constitution.pdf` | Constitution of India |
| `ipc_1860.pdf`, `crpc_1973.pdf`, `iea_1872.pdf` | _(optional)_ repealed codes, for "what changed" questions |

**2. Build the index** (CPU, a few minutes):

```bash
make index
# INFO BNS: 358 sections, 412 chunks (expected 358, coverage 100%)
```

**3. Run it:**

```bash
make ui     # Streamlit at http://localhost:8501
make api    # FastAPI at http://localhost:8000/docs
```

```bash
curl -X POST localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "IPC 420 is now which section and what is the punishment?"}'
```

## IPC → BNS mapping

The mapping lives in `data/mappings/ipc_to_bns.csv`. The seed rows are marked `verified=false`, and the UI shows a warning badge for them until each row is checked against the official comparative table published by the Ministry of Home Affairs.

## Project structure

```
src/legal_copilot/
  ingest/       pdf_parser.py, chunker.py, build_index.py
  retrieval/    bm25.py, dense.py, fusion.py, reranker.py, router.py, hybrid.py
  generation/   llm.py, prompts.py, citations.py
  pipeline.py   route → retrieve → generate → validate
  api/main.py   FastAPI
app/            Streamlit UI
config/         settings.yaml + corpora/*.yaml
tests/          synthetic fixtures + fake models: runs in <1 s, no downloads
```

## Testing

```bash
make test   # 23 tests: parsing, BM25, RRF, router, refusal, citation validation, API
make lint
```

CI (GitHub Actions) runs lint and tests on Python 3.10 and 3.12 for every push.

## Roadmap

- [x] Section-aware ingestion, hybrid retrieval, reranking, IPC→BNS router
- [x] Citation validation and refusal policy, FastAPI + Streamlit, Docker, CI
- [ ] **Stage 2:** evaluation set (~150 Q&A pairs), Ragas/LLM-as-judge metrics, calibrated refusal threshold
- [ ] Langfuse tracing, response caching
- [ ] Deploy to Hugging Face Spaces
- [ ] EU AI Act corpus (multi-jurisdiction)

## Disclaimer

This tool gives general information drawn from statute text. It is **not legal advice**. Statutes are amended, and case law is not covered.

## License

MIT
