"""Chat models through LangChain. The API key is read from the environment only.

Providers:
  gemini  - Google Gemini API (free tier available)         needs GOOGLE_API_KEY
  groq    - Groq (free tier available, OpenAI-compatible)   needs GROQ_API_KEY
  openai  - OpenAI                                          needs OPENAI_API_KEY
  ollama  - a local model through Ollama, fully offline     no key needed
"""
import os

from langchain_core.language_models import BaseChatModel

from .config import PRICES, settings


class MissingAPIKey(RuntimeError):
    pass


def _key(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise MissingAPIKey(f"{name} is not set. Add it to your environment / Streamlit secrets.")
    return value


def get_chat_model(provider: str | None = None, model: str | None = None,
                   temperature: float | None = None, max_tokens: int | None = None) -> BaseChatModel:
    provider = (provider or settings.provider).lower()
    model = model or settings.model
    temperature = settings.temperature if temperature is None else temperature
    max_tokens = max_tokens or settings.max_output_tokens

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=model, google_api_key=_key("GOOGLE_API_KEY"),
                                      temperature=temperature, max_output_tokens=max_tokens, max_retries=2)

    from langchain_openai import ChatOpenAI
    if provider == "groq":
        return ChatOpenAI(model=model, api_key=_key("GROQ_API_KEY"), base_url="https://api.groq.com/openai/v1",
                          temperature=temperature, max_tokens=max_tokens, stream_usage=True, max_retries=2)
    if provider == "openai":
        return ChatOpenAI(model=model, api_key=_key("OPENAI_API_KEY"),
                          temperature=temperature, max_tokens=max_tokens, stream_usage=True, max_retries=2)
    if provider == "ollama":
        # Ollama serves an OpenAI-compatible API at <OLLAMA_BASE_URL>/v1 (no key needed)
        return ChatOpenAI(model=model, api_key="ollama", base_url=settings.ollama_base_url.rstrip("/") + "/v1",
                          temperature=temperature, max_tokens=max_tokens, stream_usage=True,
                          timeout=600, max_retries=1)
    raise ValueError(f"Unknown LLM_PROVIDER: {provider}")


def text_of(content) -> str:
    """Message content can be a string or a list of parts (Gemini); return the text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content
                       if not (isinstance(p, dict) and p.get("type") in ("thinking", "reasoning")))
    return str(content or "")


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    price_in, price_out = PRICES.get(model, (0.0, 0.0))
    return (input_tokens * price_in + output_tokens * price_out) / 1_000_000
