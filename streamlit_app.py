"""DocuMind chat UI (Streamlit). Talks to the FastAPI backend over HTTP.

Streamlit Community Cloud runs a single process, so unless BACKEND_URL is set this app
starts the FastAPI backend itself in a background thread on 127.0.0.1:8000.
API keys are read on the server (Streamlit secrets / environment) and never reach the browser.
"""
import html
import json
import os
import re
import threading
import time
import uuid

import httpx
import streamlit as st

st.set_page_config(page_title="DocuMind – chat with your PDFs", page_icon="📄", layout="wide")

# ---------- secrets -> environment (server side only) ----------
for _key in ("LLM_PROVIDER", "LLM_MODEL", "GOOGLE_API_KEY", "GROQ_API_KEY", "OPENAI_API_KEY",
             "OLLAMA_BASE_URL", "CHUNKING", "TOP_K", "MIN_RELEVANCE"):
    try:
        if _key in st.secrets and not os.getenv(_key):
            os.environ[_key] = str(st.secrets[_key])
    except Exception:  # no secrets file locally
        break


@st.cache_resource(show_spinner="Starting the backend and indexing the sample documents (first start takes about a minute)…")
def start_backend() -> str:
    url = os.getenv("BACKEND_URL")
    if url:
        return url.rstrip("/")
    import uvicorn
    from backend.api import app, sample_library

    sample_library()  # build the sample index (downloads the small embedding models on first run)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=8000, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(100):
        try:
            if httpx.get("http://127.0.0.1:8000/health", timeout=2).status_code == 200:
                break
        except httpx.HTTPError:
            time.sleep(0.2)
    return "http://127.0.0.1:8000"


API = start_backend()

EXAMPLES = [
    "How many first-aiders does an office with 60 employees need?",
    "When must a workplace injury be reported under RIDDOR?",
    "What is the minimum temperature for an office?",
    "Do I have to pay for an employee's glasses for computer work?",
    "دفتر میں کم از کم درجہ حرارت کتنا ہونا چاہیے؟",
    "What is the national minimum wage in the UK?",
]

# ---------- session state ----------
ss = st.session_state
ss.setdefault("messages", [])
ss.setdefault("my_library", "u-" + uuid.uuid4().hex[:16])
ss.setdefault("usage", {"input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0, "questions": 0})
ss.setdefault("pending", None)

st.markdown("""<style>
.urdu {direction: rtl; text-align: right; font-size: 1.1rem; line-height: 2;}
.snippet {border-left: 3px solid #4f8bf9; padding: 0.4rem 0.8rem; background: rgba(79,139,249,0.07);
          font-size: 0.92rem; white-space: pre-wrap;}
</style>""", unsafe_allow_html=True)


def api_get(path, **params):
    r = httpx.get(f"{API}{path}", params=params, timeout=60)
    r.raise_for_status()
    return r.json()


@st.cache_data(show_spinner=False, max_entries=64)
def page_png(library: str, doc_id: str, page: int) -> bytes:
    r = httpx.get(f"{API}/page.png", params={"library": library, "doc_id": doc_id, "page": page}, timeout=60)
    r.raise_for_status()
    return r.content


def is_urdu(text: str) -> bool:
    return sum("؀" <= ch <= "ۿ" for ch in text) >= 3


def show_text(text: str):
    if is_urdu(text):
        st.markdown(f'<div class="urdu">{html.escape(text)}</div>', unsafe_allow_html=True)
    else:
        st.markdown(text)


def show_sources(sources: list[dict], library: str, key: str):
    if not sources:
        return
    st.caption("Sources (click to view the passage):")
    for s in sorted(sources, key=lambda s: s["n"]):
        toggle_key = f"{key}-{s['n']}"
        # stays open after the rerun that the toggle triggers
        with st.expander(f"[{s['n']}]  {s['title']} — page {s['page']}", expanded=bool(ss.get(toggle_key))):
            passage = re.sub(r"\n(?!•)", " ", s["text"])  # re-flow PDF line breaks, keep bullets
            st.markdown(f'<div class="snippet">{html.escape(passage)}</div>', unsafe_allow_html=True)
            if st.toggle("Show the full page", key=toggle_key):
                try:
                    st.image(page_png(library, s["doc_id"], s["page"]), width="stretch")
                except httpx.HTTPError:
                    st.warning("Could not load the page image.")


# ---------- sidebar ----------
with st.sidebar:
    st.title("📄 DocuMind")
    st.caption("Ask questions about PDFs and get answers with page citations.")
    source = st.radio("Documents to chat with", ["Sample: UK workplace safety guides", "My uploaded PDFs"])
    library = "sample" if source.startswith("Sample") else ss.my_library

    if library != "sample":
        files = st.file_uploader("Upload PDFs (text-based, up to 20 MB each)", type=["pdf"],
                                 accept_multiple_files=True)
        if files and st.button("Add to my library", type="primary", width="stretch"):
            with st.spinner("Reading, chunking and indexing…"):
                r = httpx.post(f"{API}/documents", params={"library": library},
                               files=[("files", (f.name, f.getvalue(), "application/pdf")) for f in files],
                               timeout=600)
            if r.status_code == 200:
                res = r.json()
                for d in res["added"]:
                    st.success(f"Added {d['title']} ({d['pages']} pages, {d['chunks']} chunks)")
                for e in res["errors"]:
                    st.error(e)
            else:
                st.error(r.json().get("detail", "Upload failed."))

    docs = api_get("/documents", library=library)["documents"]
    labels = {d["doc_id"]: f"{d['title']} ({d['pages']} p.)" for d in docs}
    if docs:
        chosen = st.multiselect("Search only in (optional)", options=list(labels), format_func=labels.get,
                                placeholder="All documents")
        if library != "sample":
            gone = st.selectbox("Remove a document", ["—"] + list(labels), format_func=lambda k: labels.get(k, k))
            if gone != "—" and st.button("Remove", width="stretch"):
                httpx.delete(f"{API}/documents/{gone}", params={"library": library}, timeout=30)
                st.rerun()
    else:
        chosen = []
        st.info("No documents yet. Upload PDFs above.")

    st.divider()
    health = api_get("/health")
    st.markdown(f"**Model:** `{health['llm_provider']} / {health['llm_model']}`  \n"
                f"**Retrieval:** hybrid (BM25 + vectors) + re-ranking, `{health['chunking']}` chunks")
    usage_box = st.empty()  # filled at the end of the run, after any new answer
    if st.button("Clear chat", width="stretch"):
        ss.messages = []
        st.rerun()
    st.caption("Sample documents: HSE guidance, contains public sector information licensed under the "
               "Open Government Licence v3.0. Answers can contain mistakes – check the cited page. "
               "Don't upload confidential documents to the public demo.")

# ---------- chat ----------
st.header("Chat with your documents")
if library == "sample":
    st.caption("Nine UK Health and Safety Executive (HSE) guides: first aid, RIDDOR accident reporting, "
               "display screen equipment, manual handling, lone working, stress, welfare, training.")

question = st.chat_input("Ask a question about the documents (English or اردو)…")
if ss.pending:
    question, ss.pending = ss.pending, None

if not ss.messages and not question:
    st.write("Try a question:")
    cols = st.columns(3)
    for i, q in enumerate(EXAMPLES):
        if cols[i % 3].button(q, key=f"ex{i}", width="stretch"):
            ss.pending = q
            st.rerun()

for i, m in enumerate(ss.messages):
    with st.chat_message(m["role"]):
        show_text(m["content"])
        if m["role"] == "assistant":
            show_sources(m.get("sources", []), m.get("library", library), key=f"m{i}")
            if m.get("usage"):
                us = m["usage"]
                st.caption(f"{us.get('input_tokens', 0) + us.get('output_tokens', 0):,} tokens"
                           f"{' (estimated)' if us.get('estimated') else ''} · {us.get('seconds', 0):.1f}s")

if question:
    if not docs:
        st.warning("Add at least one document first.")
        st.stop()
    history = [{"role": m["role"], "content": m["content"]} for m in ss.messages][-6:]
    ss.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        show_text(question)

    with st.chat_message("assistant"):
        result = {"sources": [], "done": None, "error": None}
        status = st.empty()

        def tokens():
            payload = {"question": question, "library": library, "history": history, "doc_ids": chosen or None}
            with httpx.stream("POST", f"{API}/chat", json=payload, timeout=httpx.Timeout(300, connect=10)) as r:
                if r.status_code != 200:
                    result["error"] = f"Backend error {r.status_code}"
                    return
                for line in r.iter_lines():
                    if not line:
                        continue
                    ev = json.loads(line)
                    if ev["type"] == "status":
                        status.caption(ev["text"])
                    elif ev["type"] == "token":
                        status.empty()
                        yield ev["text"]
                    elif ev["type"] == "sources":
                        result["sources"] = ev["sources"]
                    elif ev["type"] == "done":
                        result["done"] = ev
                    elif ev["type"] == "error":
                        result["error"] = ev["text"]

        if is_urdu(question):  # stream into a right-to-left block
            box, text = st.empty(), ""
            for piece in tokens():
                text += piece
                box.markdown(f'<div class="urdu">{html.escape(text)}</div>', unsafe_allow_html=True)
        else:
            text = st.write_stream(tokens())
        status.empty()
        if result["error"]:
            st.error(result["error"])
        else:
            usage = (result["done"] or {}).get("usage", {})
            show_sources(result["sources"], library, key=f"m{len(ss.messages)}")
            st.caption(f"{usage.get('input_tokens', 0) + usage.get('output_tokens', 0):,} tokens"
                       f"{' (estimated)' if usage.get('estimated') else ''} · {usage.get('seconds', 0):.1f}s")
            ss.messages.append({"role": "assistant", "content": text or "", "sources": result["sources"],
                                "usage": usage, "library": library})
            ss.usage["questions"] += 1
            for k in ("input_tokens", "output_tokens", "cost_usd"):
                ss.usage[k] += usage.get(k, 0) or 0

u = ss.usage
usage_box.markdown(f"**This session:** {u['questions']} questions · {u['input_tokens'] + u['output_tokens']:,} tokens "
                   f"· ≈ ${u['cost_usd']:.4f} at paid-tier prices")
