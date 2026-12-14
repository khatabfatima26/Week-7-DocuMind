# 📄 DocuMind: chat with your PDFs, with page citations (RAG)

**Week 7 project: LLMs and Retrieval-Augmented Generation (Machine Learning internship)**

| | |
|---|---|
| 🚀 **Live demo** | https://documind-rag-chat.streamlit.app |
| 💻 **Code** | https://github.com/khatabfatima26/Week-7-DocuMind |

## Problem
Students, lawyers and employees waste hours searching long PDFs such as policies, handbooks and regulations.
**DocuMind** lets you upload PDFs and ask questions in plain English or Urdu. Each answer:
- is written **only from your documents**, and streamed as it is generated;
- **cites the document and page** for every fact; click a citation to see the exact passage and the full PDF page;
- says **"I could not find this in the documents."** instead of making something up;
- remembers the conversation, so follow-up questions like *"and for a warehouse?"* work.

![Answer with citations](results/screenshots/app_answer.png)

## How it works
```
PDF ──► pages (pypdf) ──► chunks (LangChain splitter, page number kept) ──► embeddings (bge-small, local)
                                                                              │
                                                     ChromaDB (vectors + metadata)   BM25 (keywords)
                                                                              │
question ─► [rewrite follow-up / Urdu → English query] ─► hybrid search (RRF) ─► cross-encoder re-ranking ─► top 5
                                                                              │
              best passage irrelevant (score < MIN_RELEVANCE)? ──yes──► "I could not find this in the documents."
                                                                              │ no
                        LLM (Gemini / Groq / OpenAI / offline Ollama) with a citation prompt ─► streamed answer [1][2]
                                                                              │
                                     citations [n] ─► document + page + passage, shown in the UI
```
- **Backend:** FastAPI (`backend/api.py`), with endpoints for uploading, listing and deleting documents, streamed chat (NDJSON events), page images and health. Interactive docs at `/docs`.
- **Frontend:** Streamlit (`streamlit_app.py`). It talks to the backend over HTTP only. On Streamlit Cloud it starts the backend in a background thread in the same container.
- **RAG core:** the `documind/` package (`loader.py`, `chunking.py`, `index.py`, `llm.py`, `rag.py`), reused by the API, the UI, the notebooks and the evaluation.
- **Embeddings and re-ranker** run locally on CPU (`BAAI/bge-small-en-v1.5`, `ms-marco-MiniLM-L-6-v2` via fastembed/ONNX). Only answer generation calls an LLM API.
- **"I don't know" has two layers:** (1) if the best re-ranked passage scores below `-5`, the question is refused **without calling the LLM** (cheap, and it can't hallucinate); (2) otherwise the prompt requires the exact refusal sentence when the passages don't contain the answer.
- **Metadata filtering:** "Search only in…" limits the search to chosen documents (a Chroma `where` filter on `doc_id`).
- **Cost and token tracking:** tokens and time are shown under every answer, plus a session total with the estimated paid-tier cost.
- **API keys** are read from environment variables or Streamlit **Secrets** on the server. They are never in the repo (`.env` and `secrets.toml` are git-ignored; only `*.example` files are committed) and never sent to the browser.

## Dataset (sample documents)
Nine UK **Health and Safety Executive (HSE)** guidance leaflets, 78 pages and about 24,000 words. They work like a company's health-and-safety policy pack, and they overlap on purpose (two welfare guides, two guides on stress), which makes retrieval harder.

| File | Title | Pages |
|---|---|:-:|
| indg36 | Working with display screen equipment (DSE) | 6 |
| indg73 | Protecting lone workers | 16 |
| indg143 | Manual handling at work | 16 |
| indg214 | First aid at work – your questions answered | 8 |
| indg244 | Workplace health, safety and welfare | 8 |
| indg293 | Welfare at work | 4 |
| indg345 | Health and safety training | 6 |
| indg430 | How to tackle work-related stress | 9 |
| indg453 | Reporting accidents and incidents at work (RIDDOR) | 5 |

*Contains public sector information published by the Health and Safety Executive and licensed under the
[Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).*
You can also upload your own PDFs in the app (text-based PDFs; scanned PDFs would need OCR).

## Evaluation
**Evaluation set** (`eval/qa.jsonl`): **55 hand-written questions**, each checked against the PDFs and labelled with the correct document and page(s):
- **40 answerable**, including 1 that needs three documents;
- **10 out-of-scope**: 6 unrelated (minimum wage, World Cup…) and 4 that *sound* related but aren't answered in the documents (e.g. *"What is the fine for failing to report under RIDDOR?"*);
- **5 in Urdu** (bonus).

**Setup.** For a free and reproducible evaluation, answers were generated with **Qwen3-4B-Instruct running locally**. This is the same model as the app's offline Ollama mode. The same model was the RAGAS judge. It is far smaller than the Gemini model in the live demo, so these scores are a **conservative lower bound**. The two runs differ **only in the chunking strategy**.

| Metric | Fixed 1,000 chars, no overlap | Recursive 600 chars, 120 overlap |
|---|:-:|:-:|
| RAGAS faithfulness | 0.925 | 0.944 |
| RAGAS answer relevancy | 0.929 | 0.927 |
| RAGAS context precision (page IDs) | 0.301 | 0.349 |
| RAGAS context recall (page IDs) | 0.986 | 0.986 |
| Semantic similarity to reference answer | 0.822 | 0.826 |
| Answered (of 40 answerable) | 37/40 | 36/40 |
| Citation points to a correct page | 100% | 100% |
| Share of cited pages that are correct | 92% | 91% |
| Out-of-scope questions refused (of 10) | 10/10 | 10/10 |
| Urdu questions answered in Urdu (of 5) | 4/5 | 4/5 |
| Mean tokens per answer (prompt + answer) | 1,484 | 966 |

![Chunking comparison](results/chunking_comparison.png)

**What the evaluation shows**
- **Hallucinations are rare and refusals work.** Faithfulness is 0.93–0.94, meaning almost every claim is supported by the retrieved passages. All **10/10 out-of-scope questions were refused** with both chunkers: 8 before the LLM was even called (the retrieval threshold), and the 2 that *sound* related (forklift examinations, the RIDDOR fine) by the LLM following the prompt. None was answered with a made-up fact.
- **Citations point to the right page.** Every answered question cited at least one correct page (**100%**), and 91–92% of all cited pages were correct pages. The rest are related pages from the same guide.
- **The price of caution is some false refusals:** 3–4 of the 40 answerable questions got "I could not find this…" (e.g. *"Which fractures are not specified injuries?"*, where the answer is a negative phrasing inside a list). This is the usual trade-off of a strict "don't guess" prompt with a small model.
- **Low faithfulness flags wrong answers.** The lowest scores (0.5–0.67) mark answers that mix up details, e.g. "report after three days" instead of seven for RIDDOR (three days is the *recording* rule). RAGAS caught them without a human checking every answer.
- **Context precision looks low by design.** The LLM always gets 5 passages, and most questions have one correct page, so the best possible score is often 0.2–0.4. **Context recall (0.986)** is the important number: the correct page was retrieved for 39 of 40 questions.

**Chunking comparison.** Quality is almost a tie: recursive is slightly higher on faithfulness (0.944 vs 0.925) and context precision (0.35 vs 0.30), equal on relevancy and citations, and answered one question fewer. The clear difference is cost: **recursive chunks need 35% fewer tokens per answer** (966 vs 1,484), because the 5 passages are shorter. That makes every answer cheaper and faster for the same quality, so **`recursive` is the default**. With 36–37 answers per strategy, the quality differences are within noise; the token saving is not.

*Notes:* RAGAS faithfulness covers 72 of the 73 answered questions; the judge failed to produce valid output for one answer twice, and it was left out. To keep the local judge fast, the faithfulness prompt asks for one-sentence reasons; the verdicts are unchanged.

### Retrieval: hybrid search and re-ranking (no LLM needed)
Is a correct page among the retrieved passages? (40 answerable questions, top 5)

| Chunking | Search | Hit@1 | Hit@5 | MRR@5 |
|---|---|:-:|:-:|:-:|
| fixed | Vector only | 78% | 95% | 0.854 |
| fixed | BM25 only | 78% | 95% | 0.831 |
| fixed | Hybrid (RRF) | 72% | 98% | 0.840 |
| fixed | Hybrid + re-ranking | 92% | 98% | 0.942 |
| recursive | Vector only | 78% | 95% | 0.840 |
| recursive | BM25 only | 75% | 95% | 0.829 |
| recursive | Hybrid (RRF) | 78% | 98% | 0.845 |
| recursive | Hybrid + re-ranking | 92% | 95% | 0.938 |

- Vector search and BM25 are about equally good on their own. Fusing them (Reciprocal Rank Fusion) mainly improves Hit@5, because each finds questions the other misses.
- The **cross-encoder re-ranker is the biggest single improvement**: Hit@1 rises from about 75% to **92%**.
- **Choosing the refusal threshold:** unrelated questions score about −11 to −6 for their best passage, while every answerable question scores above −2.3. The threshold is set at **−5**, with a safety margin. Questions that *sound* related still pass this check and are handled by the prompt rule (see the out-of-scope row above).

### Chunking strategies compared
| | Fixed | Recursive |
|---|---|---|
| Method | cut every 1,000 characters, no overlap | LangChain `RecursiveCharacterTextSplitter`, splitting at paragraph → line → sentence → word |
| Size and overlap | 1,000 chars, 0 overlap | 600 chars, 120 overlap |
| Chunks for the 9 PDFs | 185 (mean 808 chars) | 364 (mean 465 chars) |

Both split within a page, so each chunk keeps one page number. This is what makes page citations exact.

## Screenshots
| Citation opened: the full PDF page | "I could not find this in the documents." | On a phone |
|---|---|---|
| ![Page](results/screenshots/app_citation_page.png) | ![Refusal](results/screenshots/app_refusal.png) | ![Phone](results/screenshots/app_phone.png) |

Chatting with your own uploaded PDF:
![Upload](results/screenshots/app_upload.png)

*The screenshots were taken in offline mode (local Qwen3-4B); the live demo uses Gemini.*

## Project structure
```
Week-7-DocuMind/
├── streamlit_app.py            # chat UI (streaming, clickable citations, uploads, usage counter)
├── backend/api.py              # FastAPI backend
├── documind/                   # RAG core, reused everywhere
│   ├── config.py               # settings from environment variables / secrets
│   ├── loader.py               # PDF -> cleaned page texts
│   ├── chunking.py             # 'fixed' and 'recursive' chunking
│   ├── index.py                # ChromaDB + BM25, hybrid search (RRF), re-ranking, metadata filter
│   ├── llm.py                  # Gemini / Groq / OpenAI / Ollama via LangChain
│   ├── rag.py                  # query rewrite, refusal, citation prompt, streaming, token tracking
│   └── library.py              # loads the sample documents
├── eval/
│   ├── qa.jsonl                # 55 evaluation questions with gold pages (built by build_qa.py)
│   ├── retrieval_eval.py       # retrieval metrics (no LLM)
│   ├── run_eval.py             # answers every question with both chunking strategies
│   ├── ragas_eval.py           # RAGAS scoring
│   └── report.py               # tables + chart
├── notebooks/
│   ├── 01_documents_chunking_retrieval.ipynb   # documents, chunking, embeddings, cosine similarity, search
│   └── 02_evaluation.ipynb                      # RAGAS, citations, refusals, Urdu, cost
├── sample_docs/                # the 9 HSE PDFs
├── results/                    # answers, RAGAS scores, metrics, charts, screenshots
├── requirements.txt            # app
├── requirements-eval.txt       # + evaluation and notebooks
├── .env.example  .streamlit/secrets.toml.example   # templates; real keys are never committed
```

## How to run
Requires **Python 3.12**. Get a free Gemini API key at https://aistudio.google.com/apikey.
```bash
git clone https://github.com/khatabfatima26/Week-7-DocuMind.git
cd Week-7-DocuMind
pip install -r requirements.txt
cp .env.example .env          # then put your key in .env
# load .env into the environment (Linux/macOS: set -a; source .env; set +a)
streamlit run streamlit_app.py
```
Run the API on its own: `uvicorn backend.api:app --port 8000` (docs at http://localhost:8000/docs).
Point the UI at it with `BACKEND_URL=http://localhost:8000 streamlit run streamlit_app.py`.

Example API call:
```bash
curl -N -X POST localhost:8000/chat -H "Content-Type: application/json" \
     -d '{"question": "Does an appointed person need first-aid training?", "library": "sample"}'
```

**Fully offline mode (bonus):** install [Ollama](https://ollama.com), run `ollama pull qwen3:4b-instruct`, then start the app with `LLM_PROVIDER=ollama LLM_MODEL=qwen3:4b-instruct`. Embeddings and re-ranking are already local, so nothing leaves your computer.

**Reproduce the evaluation:**
```bash
pip install -r requirements-eval.txt
python eval/retrieval_eval.py
python eval/run_eval.py          # uses LLM_PROVIDER / LLM_MODEL
python eval/ragas_eval.py        # the same LLM is the judge
python eval/report.py
```

## Limitations
- **Tables:** PDF text extraction flattens tables, e.g. the first-aid staffing table, so a small LLM can misread which row applies. Table-aware parsing would help.
- **Small judge:** RAGAS scores come from a 4B local model, used both to answer and to judge. Judge scores are noisy for individual answers; compare the averages.
- **Same-model judging** can favour that model's own answers. A stronger, different judge (e.g. Gemini) would be more reliable.
- **Urdu:** retrieval goes through an LLM translation to English, because the embedding and re-ranking models are English-only. Quality depends on the LLM's Urdu; a multilingual embedding model would remove this step.
- **Scanned PDFs** (images of text) are not supported without OCR. Uploaded documents live in memory and are lost when the app restarts.
- **The refusal threshold** was chosen on this document set; other documents may need a different value (`MIN_RELEVANCE`).
- **Privacy:** the free Gemini tier may use prompts to improve Google's products, so don't upload confidential documents to the public demo (use offline mode for that).
- The sample documents are HSE guidance (some from 2007–2014). DocuMind answers from them as written; it is not legal advice.
