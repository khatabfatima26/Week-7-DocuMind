"""The RAG chain: question -> (rewrite) -> retrieve -> refuse or answer with citations (streamed).

`answer_stream()` yields events (plain dicts) so the same code serves the FastAPI
streaming endpoint, the Streamlit UI and the evaluation scripts:

  {"type": "status",  "text": "..."}                       progress messages
  {"type": "token",   "text": "..."}                       a piece of the answer
  {"type": "sources", "sources": [...], "refused": bool}   cited passages (doc, page, snippet)
  {"type": "done",    "answer": str, "usage": {...}, "search_query": str, "retrieved": [...]}
  {"type": "error",   "text": "..."}
"""
import re
import time

from langchain_core.messages import HumanMessage, SystemMessage

from .config import REFUSAL, REFUSAL_UR, settings
from .index import DocumentIndex
from .llm import estimate_cost, get_chat_model, text_of

URDU_RE = re.compile(r"[؀-ۿ]")

SYSTEM_PROMPT = """You are DocuMind, an assistant that answers questions using ONLY the numbered sources below.

Rules:
1. Use only facts stated in the sources. Never use outside knowledge, even if you know the answer.
2. Cite the source number in square brackets after each sentence that uses it, e.g. [1] or [2][3].
3. If the sources do not contain the answer, reply with exactly this sentence and nothing else:
   {refusal}
4. Be concise: at most 5 sentences, or a short bullet list when listing items. Keep numbers, units and names exactly as in the sources.
5. {language_rule}"""

REWRITE_PROMPT = """Rewrite the user's latest question as one short, standalone search query in English.
- If the question is in another language (for example Urdu), translate its meaning accurately into English.
- Use the conversation for context and resolve words like "it", "they" or "and how many...".
Return only the query, nothing else.

Conversation:
{history}

Latest question: {question}
Search query:"""


def is_urdu(text: str) -> bool:
    return len(URDU_RE.findall(text)) >= 3


def is_refusal(answer: str) -> bool:
    a = answer.strip().lower()
    return a.startswith("i could not find") or REFUSAL_UR in answer or a.startswith("i couldn't find")


def format_sources(hits) -> str:
    blocks = []
    for i, h in enumerate(hits, 1):
        c = h.chunk
        blocks.append(f"[{i}] ({c.title}, page {c.page})\n{c.text}")
    return "\n\n".join(blocks)


def cited_numbers(answer: str, n_sources: int) -> list[int]:
    nums = []
    for group in re.findall(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]", answer):
        for x in re.split(r"[,;]", group):
            x = int(x)
            if 1 <= x <= n_sources and x not in nums:
                nums.append(x)
    return nums


def _usage_add(total: dict, msg) -> None:
    meta = getattr(msg, "usage_metadata", None) or {}
    total["input_tokens"] += meta.get("input_tokens", 0) or 0
    total["output_tokens"] += meta.get("output_tokens", 0) or 0


def _history_text(history: list[dict]) -> str:
    return "\n".join(f"{m['role'].capitalize()}: {m['content'][:500]}" for m in history[-settings.history_turns:])


def answer_stream(index: DocumentIndex, question: str, history: list[dict] | None = None,
                  doc_ids: list[str] | None = None, llm=None, search_mode: str = "hybrid",
                  rerank: bool = True, top_k: int | None = None, min_relevance: float | None = None):
    history = history or []
    min_relevance = settings.min_relevance if min_relevance is None else min_relevance
    urdu = is_urdu(question)
    usage = {"input_tokens": 0, "output_tokens": 0, "llm_calls": 0}
    t0 = time.time()
    try:
        llm = llm or get_chat_model()
    except Exception as e:  # missing key, bad provider
        yield {"type": "error", "text": str(e)}
        return

    # 1. Make the question searchable: standalone (follow-ups) and in English (Urdu questions).
    search_query = question
    if history or urdu:
        yield {"type": "status", "text": "Understanding the question…"}
        msg = llm.invoke([HumanMessage(REWRITE_PROMPT.format(
            history=_history_text(history) or "(none)", question=question))])
        usage["llm_calls"] += 1
        _usage_add(usage, msg)
        rewritten = text_of(msg.content).strip().strip('"').splitlines()
        if rewritten and rewritten[0].strip():
            search_query = rewritten[0].strip()

    # 2. Retrieve.
    yield {"type": "status", "text": "Searching the documents…"}
    hits = index.search(search_query, k=top_k or settings.top_k, mode=search_mode, rerank=rerank, doc_ids=doc_ids)
    retrieved = [{"chunk_id": h.chunk.chunk_id, "doc_id": h.chunk.doc_id, "title": h.chunk.title,
                  "page": h.chunk.page, "score": round(h.score, 4), "text": h.chunk.text} for h in hits]

    refusal = REFUSAL_UR if urdu else REFUSAL
    # 3a. Nothing relevant -> refuse without asking the LLM (cheap and can't hallucinate).
    if not hits or (rerank and hits[0].rerank is not None and hits[0].rerank < min_relevance):
        yield {"type": "token", "text": refusal}
        yield {"type": "sources", "sources": [], "refused": True}
        yield {"type": "done", "answer": refusal, "refused": True, "refused_by": "retrieval",
               "search_query": search_query, "retrieved": retrieved,
               "usage": {**usage, "cost_usd": 0.0, "seconds": round(time.time() - t0, 2)}}
        return

    # 3b. Answer from the sources, streaming tokens.
    language_rule = ("Answer in Urdu (اردو), because the question is in Urdu. If you cannot find the answer, "
                     f"reply exactly: {REFUSAL_UR}") if urdu else "Answer in English."
    # Conversation memory: earlier turns are given as context inside the prompt, and the
    # latest question is stated explicitly (small models otherwise repeat the last answer).
    prompt = f"Sources:\n\n{format_sources(hits)}\n\n"
    if history:
        prompt += f"Earlier conversation (context only):\n{_history_text(history)}\n\n"
    prompt += f"Question to answer now: {question}"
    if search_query != question:
        prompt += f"\n(Meaning: {search_query})"
    messages = [SystemMessage(SYSTEM_PROMPT.format(refusal=refusal, language_rule=language_rule)),
                HumanMessage(prompt)]

    yield {"type": "status", "text": "Writing the answer…"}
    answer = ""
    stream_usage = {"input_tokens": 0, "output_tokens": 0}
    try:
        for chunk in llm.stream(messages):
            piece = text_of(chunk.content)
            if piece:
                answer += piece
                yield {"type": "token", "text": piece}
            _usage_add(stream_usage, chunk)
    except Exception as e:
        yield {"type": "error", "text": f"The language model failed: {e}"}
        return
    usage["llm_calls"] += 1
    answer = answer.strip()
    if stream_usage["input_tokens"] == 0:
        # Some servers (e.g. llama.cpp) don't report token usage when streaming: estimate ~4 chars/token.
        stream_usage["input_tokens"] = sum(len(text_of(m.content)) for m in messages) // 4
        stream_usage["output_tokens"] = max(1, len(answer) // 4)
        usage["estimated"] = True
    usage["input_tokens"] += stream_usage["input_tokens"]
    usage["output_tokens"] += stream_usage["output_tokens"]

    refused = is_refusal(answer)
    nums = [] if refused else cited_numbers(answer, len(hits))
    sources = [{"n": n, **retrieved[n - 1]} for n in nums]
    yield {"type": "sources", "sources": sources, "refused": refused}
    usage["cost_usd"] = round(estimate_cost(getattr(llm, "model", "") or getattr(llm, "model_name", "") or settings.model,
                                            usage["input_tokens"], usage["output_tokens"]), 6)
    usage["seconds"] = round(time.time() - t0, 2)
    yield {"type": "done", "answer": answer, "refused": refused, "refused_by": "llm" if refused else None,
           "search_query": search_query, "retrieved": retrieved, "usage": usage}


def answer(index: DocumentIndex, question: str, **kwargs) -> dict:
    """Non-streaming helper: returns the final 'done' event plus the cited sources."""
    result, sources = {}, []
    for event in answer_stream(index, question, **kwargs):
        if event["type"] == "sources":
            sources = event["sources"]
        elif event["type"] == "done":
            result = event
        elif event["type"] == "error":
            raise RuntimeError(event["text"])
    result["sources"] = sources
    return result
