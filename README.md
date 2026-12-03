# ⚖️ Indian Legal Copilot

**A verifiable, measured assistant for India's 2024 criminal-law transition.** It answers questions from the text of the BNS, BNSS, BSA and the Constitution, cites every claim and checks those citations against what it retrieved, converts old IPC/CrPC/Evidence Act references in real documents, and refuses instead of guessing.

> **Live demo:** [indian-legal-copilot.streamlit.app](https://indian-legal-copilot.streamlit.app) · **Retrieval:** correct section in top 5 for 100% of 93 answerable test questions, top 1 for 92.5% · **Refusal:** 95% of out-of-scope questions declined ([details](#results))

---

## Why not just ask ChatGPT, Gemini or Claude?

In July 2024 the **IPC → BNS**, **CrPC → BNSS** and **Evidence Act → BSA** changes renumbered almost every provision. General assistants learned the law from decades of IPC-era text, so they tend to:

| Problem with general chatbots | What this project does instead |
|---|---|
| Cite **outdated** IPC/CrPC numbers, or mix old and new | Router + official mapping table pin the **current** provision into the context |
| **Invent** section numbers | Every citation is checked against the retrieved statute text; invalid ones are dropped, and answers with none are refused |
| Can't show **where** an answer comes from | Each answer links to the exact section text, with the version date of that text |
| Get **bailable / cognizable** wrong | Read from the BNSS First Schedule table, not generated |
| Answer questions, but don't handle **documents** | Converts a whole FIR or chargesheet in one pass, deterministically |
| Accuracy is a **feeling** | Benchmarked: same questions, copilot vs. the same LLM without retrieval ([Evaluation](#evaluation)) |

And it doesn't compete with those assistants: it exposes an **MCP server**, so Claude, Cursor or any agent can call it for verified Indian-law lookups.

## Features

| | Feature | How |
|---|---|---|
| 💬 | **Grounded Q&A** with checked citations | Hybrid retrieval → rerank → LLM → citation validator → refusal policy |
| 📄 | **FIR / document converter** | Finds every reference, including FIR lists like `u/s 302/34 IPC` or `sections 323, 504 and 506 IPC`, maps each to BNS/BNSS/BSA, and annotates the text in place |
| 🔀 | **Old vs new comparison** | Word-level diff of e.g. IPC 420 vs BNS 318, with changes to penalties and numbers highlighted (no LLM) |
| 🗂️ | **Offence fact cards** | Punishment, cognizable, bailable and trial court, parsed from the BNSS First Schedule and attached to answers |
| 🇮🇳 | **Hindi & Hinglish** | `चोरी की सज़ा क्या है?` or `chori ki saza kya hai?` → language detection → LLM query rewrite into English legal terms → answer in the user's language. The router understands `धारा` / `dhara` and `अनुच्छेद` / `anuchhed` |
| 🔌 | **MCP server** | 5 tools usable from Claude Desktop, Cursor and other MCP clients |
| 📅 | **Version awareness** | The `[As on …]` date is parsed from each India Code PDF and shown with every answer |
| 🔒 | **Fully local mode** | `make local` runs the LLM through Ollama, so documents never leave your machine |
| 📊 | **Evaluation harness** | Benchmark vs. general LLMs, retrieval ablations, LLM-as-judge, refusal calibration, CI quality gate |

## Architecture

```mermaid
flowchart LR
    Q[Question<br/>EN / HI / Hinglish] --> LANG[Language detect<br/>+ query rewrite]
    LANG --> R[Router<br/>refs, FIR lists, धारा]
    R -- old code --> MAP[(IPC→BNS<br/>mapping)]
    LANG --> B[BM25]
    LANG --> D[Dense<br/>bge-small]
    B & D --> F[RRF fusion] --> X[Cross-encoder<br/>rerank]
    X --> G{score ≥<br/>calibrated threshold?}
    G -- no --> REF[Refuse]
    MAP -- pinned sections --> C[Context]
    G -- yes --> C
    OC[(Offence cards<br/>BNSS Sch. I)] --> C
    C --> L[LLM<br/>Groq / Gemini / Ollama] --> V[Citation validator]
    V -- none valid --> REF
    V --> A[Answer + sources<br/>+ cards + as-on date]
```

| Stage | Choice | Why |
|---|---|---|
| Parsing | Section-aware chunker over India Code PDFs | One chunk = one citable section. Footnotes and the arrangement table are filtered out. A coverage check compares parsed counts against the official totals (BNS 358, BNSS 531, BSA 170). |
| Lexical | BM25, written from scratch | Exact legal terms matter ("cognizable", "dowry death"). |
| Dense | `BAAI/bge-small-en-v1.5`, NumPy cosine | ~3k chunks: exact search takes <5 ms, so no vector DB is needed yet. |
| Fusion / rerank | RRF (k=60) → `ms-marco-MiniLM-L-6-v2` | Merges rankings without score calibration. The reranker score also drives refusal. |
| Generation | Any OpenAI-compatible endpoint | Free tiers, no lock-in, local via Ollama. |
| Guardrails | Citation validation, strict mode, calibrated refusal | Groundedness you can measure. |

## Evaluation

The eval set is built so labels are **correct by construction**:

- **semantic:** an LLM reads one section and writes a question it answers, without naming the section.
- **direct_lookup:** template questions that name a section.
- **legacy_mapping:** questions generated from the IPC→BNS table.
- **out_of_scope:** 20 hand-written questions the corpus can't answer (tax, visas, other Acts), to test refusal.

```bash
make dataset         # generate eval/dataset.jsonl (then review it)
make eval            # retrieval metrics + quality gate (no API calls)
make eval-ablation   # bm25 vs dense vs hybrid vs +rerank vs +router
make eval-compare    # copilot vs closed-book LLMs, with LLM-as-judge
python -m legal_copilot.eval.calibrate eval/results/<run>/results.jsonl   # refusal threshold
```

**Metrics:**
- **Retrieval:** hit@1/3/5 and MRR.
- **Citations:** correct-citation rate, citation precision, and (closed-book) the share of *outdated* and *nonexistent* citations.
- **Answer quality:** faithfulness and correctness (LLM-as-judge).
- **Refusal:** refusal recall, unsafe-answer rate and false-refusal rate.
- **Cost:** p50/p95 latency, tokens and cost per query.

### Results

Measured in GitHub Actions on the real index (1,688 chunks from BNS, BNSS, BSA and the Constitution) with the real models, on **113 questions**:

- 52 hand-written situation questions that never name a section,
- 30 direct section lookups,
- 11 old-code (IPC) questions,
- 20 out-of-scope questions.

Reports: [`eval/reports/`](eval/reports).

**Ablation: what each component adds**

| | BM25 | Dense | Hybrid (RRF) | + Rerank | + Router (full) |
|---|---|---|---|---|---|
| Hit@1 | 48.4% | 44.1% | 46.2% | 55.9% | **92.5%** |
| Hit@5 | 63.4% | 54.8% | 59.1% | 69.9% | **100%** |
| MRR | 0.542 | 0.485 | 0.514 | 0.619 | **0.954** |
| Out-of-scope refused | 0% | 0% | 0% | 90% | 90% → **95%** after calibration |
| Answerable wrongly refused | 0% | 0% | 0% | 8.6% | **1.9%** |

**On the hardest slice** (52 situation questions such as *"Someone grabs a woman's gold chain and runs away. Which offence?"* → BNS s.304):
- BM25 alone: Hit@1 75.0%, MRR 0.819.
- Full system: **Hit@1 86.5%, Hit@5 100%, MRR 0.918**.

The router takes old-code and direct questions (e.g. *"IPC 420 is now which section?"*) from 0–37% to 100%. That is exactly the gap general chatbots fall into.

**Honest caveats:**
- The test set is small (113 items), and the refusal threshold was calibrated on it, so the refusal numbers are optimistic.
- Reranking costs ~2.4 s per query on a CI CPU.
- Answer-level metrics (faithfulness, correct-citation rate) and the closed-book comparison against general LLMs need an LLM API key: run `make eval-compare`.

## Quickstart

```bash
git clone https://github.com/Jigyashu789/indian-legal-copilot && cd indian-legal-copilot
python -m venv .venv && source .venv/bin/activate
make install
cp .env.example .env              # add a free Groq or Gemini key
python -m legal_copilot.ingest.fetch   # download statute PDFs (see note below)
make index                        # parse, embed, extract offence cards
make ui                           # http://localhost:8501
```

**PDFs:** India Code sometimes blocks automated downloads. If `fetch` fails, download these in a browser from [indiacode.gov.in](https://www.indiacode.gov.in) and save them as `data/raw/india/bns_2023.pdf`, `bnss_2023.pdf` and `bsa_2023.pdf`. Add `constitution.pdf`, plus `ipc_1860.pdf`, `crpc_1973.pdf` and `iea_1872.pdf` for the old-vs-new comparison. Or commit them to the repo and run the **Build index** workflow from the Actions tab: it builds and commits the index for you.

### API

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/ask` | Grounded answer with citations, mappings, offence cards |
| POST | `/convert` | Convert IPC/CrPC/IEA references in a document |
| GET | `/compare/{act}/{n}` | Old vs new provision diff |
| GET | `/offences/{n}` | BNSS First Schedule classification of a BNS offence |
| GET | `/sections/{act}/{n}` | Full text of a provision |

`make api`, then open http://localhost:8000/docs

### MCP (use it from Claude Desktop / Cursor)

```json
{ "mcpServers": { "indian-law": {
    "command": "python", "args": ["-m", "legal_copilot.mcp_server"],
    "env": { "LLM_API_KEY": "..." } } } }
```

Tools: `ask_indian_law`, `lookup_section`, `convert_old_sections`, `compare_old_and_new`, `offence_classification`.

### Fully local

```bash
ollama pull llama3.1:8b && make local
```

## Data notes

- **Mapping table** (`data/mappings/ipc_to_bns.csv`): the seed rows are marked `verified=false`, and the UI shows a warning until each row is checked against the official comparative table published by the Ministry of Home Affairs. Coverage of the converter grows with this table.
- **Offence cards** are parsed from the BNSS First Schedule table. The parser keeps the raw cells for transparency.

## Project structure

```
src/legal_copilot/
  ingest/      fetch, pdf_parser, chunker, build_index
  retrieval/   bm25, dense, fusion, reranker, router, hybrid
  generation/  llm, prompts, citations
  features/    convert, compare, offence_cards, language, lookup
  eval/        generate, metrics, judge, closed_book, runner, calibrate
  pipeline.py  service.py  mcp_server.py  api/main.py
app/           Streamlit UI (Ask · Convert · Old vs new · Offence card)
.github/       CI (lint + tests), Build index, Eval gate
```

## Testing

```bash
make test    # 60+ tests on synthetic fixtures and fake models: <1 s, no downloads
```

CI runs lint and tests on Python 3.10 and 3.12. The **Eval gate** workflow runs retrieval metrics with the real models on pull requests and fails if quality drops below `config/eval_thresholds.yaml`.

## Roadmap

- [x] Hybrid retrieval, reranking, citation validation, refusal
- [x] Eval harness, closed-book benchmark, ablations, CI gate
- [x] FIR converter, old-vs-new diff, offence cards, Hindi/Hinglish, MCP, local mode
- [ ] Full official IPC→BNS / CrPC→BNSS / IEA→BSA mapping tables
- [x] First retrieval benchmark (real models, real index) + calibrated refusal
- [ ] Answer-level benchmark vs closed-book LLMs (needs API key)
- [x] Live deployment on Streamlit Community Cloud
- [ ] Langfuse tracing · EU AI Act corpus (multi-jurisdiction)

## Disclaimer

This tool gives general information drawn from statute text. It is **not legal advice**. Case law is not covered.

## License

MIT
