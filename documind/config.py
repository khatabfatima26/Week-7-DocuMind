"""Settings, read from environment variables (never hard-coded keys).

On Streamlit Cloud the values come from the app's *Secrets*; locally from a `.env`
file or your shell. See `.env.example` for every option.
"""
import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DOCS_DIR = ROOT / "sample_docs"
MODEL_CACHE = Path(os.getenv("DOCUMIND_MODEL_CACHE", ROOT / ".model_cache"))

# The answer the assistant must give when the documents don't contain the answer.
REFUSAL = "I could not find this in the documents."
REFUSAL_UR = "مجھے یہ معلومات دستاویزات میں نہیں ملیں۔"

# Price per 1M tokens (input, output) in USD, used only for the cost estimate shown in the app.
# Gemini/Groq free tiers cost nothing; the figure shows what the same usage would cost on the paid tier.
PRICES = {
    "gemini-3.1-flash-lite": (0.25, 1.50),
    "gemini-3.5-flash": (1.50, 9.00),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-flash-lite": (0.10, 0.40),
}

DEFAULT_MODELS = {
    "gemini": "gemini-3.1-flash-lite",
    "groq": "openai/gpt-oss-20b",
    "openai": "gpt-5-mini",
    "ollama": "qwen3:4b-instruct",
}


def _env(name: str, default=None):
    value = os.getenv(name)
    return value if value not in (None, "") else default


@dataclass
class Settings:
    # LLM
    provider: str = field(default_factory=lambda: _env("LLM_PROVIDER", "gemini").lower())
    model: str = field(default_factory=lambda: _env("LLM_MODEL", ""))
    temperature: float = field(default_factory=lambda: float(_env("LLM_TEMPERATURE", 0.1)))
    max_output_tokens: int = field(default_factory=lambda: int(_env("LLM_MAX_TOKENS", 700)))
    ollama_base_url: str = field(default_factory=lambda: _env("OLLAMA_BASE_URL", "http://localhost:11434"))
    # Retrieval
    embedding_model: str = field(default_factory=lambda: _env("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"))
    reranker_model: str = field(default_factory=lambda: _env("RERANKER_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2"))
    chunking: str = field(default_factory=lambda: _env("CHUNKING", "recursive"))
    top_k: int = field(default_factory=lambda: int(_env("TOP_K", 5)))
    candidates: int = field(default_factory=lambda: int(_env("CANDIDATES", 20)))
    # Below this re-ranker score the best passage is judged irrelevant and the
    # question is refused without calling the LLM (tuned in eval/run_eval.py).
    min_relevance: float = field(default_factory=lambda: float(_env("MIN_RELEVANCE", -5.0)))
    history_turns: int = field(default_factory=lambda: int(_env("HISTORY_TURNS", 6)))

    def __post_init__(self):
        if not self.model:
            self.model = DEFAULT_MODELS.get(self.provider, "")


settings = Settings()
