"""Settings loaded from YAML with environment-variable overrides.

Override any key with LC_<SECTION>__<KEY>, e.g. ``LC_RERANKER__ENABLED=false``.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class EmbeddingSettings(BaseModel):
    model: str = "BAAI/bge-small-en-v1.5"
    query_prefix: str = ""
    batch_size: int = 32


class RetrievalSettings(BaseModel):
    mode: Literal["hybrid", "bm25", "dense"] = "hybrid"
    bm25_top_k: int = 30
    dense_top_k: int = 30
    rrf_k: int = 60
    fused_top_k: int = 20
    final_top_k: int = 6


class RerankerSettings(BaseModel):
    enabled: bool = True
    model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    min_score: float = -3.0


class LLMSettings(BaseModel):
    base_url: str = "https://api.groq.com/openai/v1"
    model: str = "llama-3.3-70b-versatile"
    api_key_env: str = "LLM_API_KEY"
    temperature: float = 0.0
    max_tokens: int = 1000
    timeout_s: float = 60
    # Reasoning models (GLM-4.x Flash, Qwen3, DeepSeek-R1...) can spend the token budget on
    # hidden "thinking". True sends {"thinking": {"type": "disabled"}} (Z.ai / GLM API).
    disable_thinking: bool = False


class GenerationSettings(BaseModel):
    strict_citations: bool = True
    multilingual: bool = True  # Hindi/Hinglish query rewriting + answer in user's language


class EvalSettings(BaseModel):
    # USD per 1M tokens for your provider/model; 0 on free tiers (tokens are still reported).
    input_cost_per_1m: float = 0.0
    output_cost_per_1m: float = 0.0
    judge_model: str | None = None  # defaults to llm.model
    # Closed-book baselines: each entry overrides llm settings, e.g.
    #   {name: gemini-flash, base_url: ..., model: gemini-2.5-flash, api_key_env: GEMINI_API_KEY}
    # Empty -> the copilot's own model without retrieval (cleanest with/without comparison).
    baselines: list[dict[str, Any]] = []


class Settings(BaseModel):
    corpus: str = "config/corpora/india.yaml"
    index_dir: str = "data/index"
    embedding: EmbeddingSettings = EmbeddingSettings()
    retrieval: RetrievalSettings = RetrievalSettings()
    reranker: RerankerSettings = RerankerSettings()
    llm: LLMSettings = LLMSettings()
    generation: GenerationSettings = GenerationSettings()
    eval: EvalSettings = EvalSettings()

    def path(self, value: str) -> Path:
        """Resolve a config path relative to the project root."""
        p = Path(value)
        return p if p.is_absolute() else PROJECT_ROOT / p


class ActConfig(BaseModel):
    code: str
    name: str
    file: str
    unit: str = "section"
    expected_units: int | None = None
    aliases: list[str] = []
    replaced_by: str | None = None
    url: str | list[str] | None = None  # download source(s), tried in order


class OffenceScheduleConfig(BaseModel):
    source_act: str  # act whose PDF contains the schedule
    target_act: str  # act whose sections the schedule classifies


class CorpusConfig(BaseModel):
    name: str
    mapping_file: str | None = None
    offence_schedule: OffenceScheduleConfig | None = None
    acts: list[ActConfig]
    legacy_acts: list[ActConfig] = []

    @property
    def all_acts(self) -> list[ActConfig]:
        return self.acts + self.legacy_acts

    def act(self, code: str) -> ActConfig | None:
        return next((a for a in self.all_acts if a.code == code.upper()), None)


def _apply_env_overrides(data: dict[str, Any], prefix: str = "LC_") -> dict[str, Any]:
    for key, value in os.environ.items():
        if not key.startswith(prefix):
            continue
        parts = key[len(prefix) :].lower().split("__")
        node = data
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value  # pydantic coerces "false" -> False, "0.5" -> 0.5
    return data


def load_dotenv(path: Path = PROJECT_ROOT / ".env") -> None:
    """Minimal .env loader (KEY=VALUE lines); real env vars take precedence."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def load_settings(path: str | Path | None = None) -> Settings:
    load_dotenv()
    path = Path(path) if path else PROJECT_ROOT / "config" / "settings.yaml"
    data: dict[str, Any] = {}
    if path.exists():
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return Settings(**_apply_env_overrides(data))


def load_corpus(path: str | Path) -> CorpusConfig:
    p = Path(path)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    return CorpusConfig(**yaml.safe_load(p.read_text(encoding="utf-8")))
