"""DocuMind REST API (FastAPI).

Run locally:   uvicorn backend.api:app --port 8000
Docs:          http://localhost:8000/docs

Endpoints
  GET    /health                               status, LLM provider/model, libraries
  GET    /documents?library=...                documents in a library
  POST   /documents?library=...                upload PDFs (multipart, field "files")
  DELETE /documents/{doc_id}?library=...       remove a document
  POST   /chat                                 ask a question, streamed back as NDJSON events
  GET    /page.png?library=&doc_id=&page=      image of a PDF page (to show a citation)

Libraries: "sample" holds the bundled HSE guides (read-only). Any other library name
(the frontend uses a random id per browser session) is a private library for uploads.
The LLM API key is read from the server's environment and never sent to the browser.
"""
import io
import json
import re
import sys
import threading
import time
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from documind.config import settings  # noqa: E402
from documind.index import DocumentIndex  # noqa: E402
from documind.library import build_sample_index  # noqa: E402
from documind.loader import load_pdf  # noqa: E402
from documind.rag import answer_stream  # noqa: E402

MAX_FILES = 10
MAX_FILE_MB = 20
MAX_PRIVATE_LIBRARIES = 50
LIBRARY_RE = re.compile(r"^[a-zA-Z0-9_-]{4,64}$")

app = FastAPI(title="DocuMind API", version="1.0",
              description="Ask questions about your PDFs and get answers with page citations.")

_libraries: dict[str, DocumentIndex] = {}
_last_used: dict[str, float] = {}
_lock = threading.Lock()


def sample_library() -> DocumentIndex:
    with _lock:
        if "sample" not in _libraries:
            _libraries["sample"] = build_sample_index(settings.chunking)
        return _libraries["sample"]


def get_library(name: str, create: bool = False) -> DocumentIndex:
    if name == "sample":
        return sample_library()
    if not LIBRARY_RE.match(name):
        raise HTTPException(400, "Invalid library name.")
    with _lock:
        if name not in _libraries:
            if not create:
                raise HTTPException(404, "Library not found (no documents uploaded yet).")
            private = [k for k in _libraries if k != "sample"]
            if len(private) >= MAX_PRIVATE_LIBRARIES:   # forget the least recently used one
                oldest = min(private, key=lambda k: _last_used.get(k, 0))
                _libraries.pop(oldest).close()
                _last_used.pop(oldest, None)
            _libraries[name] = DocumentIndex(settings.chunking)
        _last_used[name] = time.time()
        return _libraries[name]


@app.get("/health")
def health():
    return {"status": "ok", "llm_provider": settings.provider, "llm_model": settings.model,
            "chunking": settings.chunking, "embedding_model": settings.embedding_model,
            "sample_documents": len(sample_library().documents)}


@app.get("/documents")
def list_documents(library: str = Query("sample")):
    try:
        lib = get_library(library)
    except HTTPException as e:
        if e.status_code == 404:
            return {"library": library, "documents": []}
        raise
    return {"library": library, "documents": list(lib.documents.values())}


@app.post("/documents")
async def upload_documents(library: str = Query(...), files: list[UploadFile] = File(...)):
    if library == "sample":
        raise HTTPException(403, "The sample library is read-only. Upload to your own library.")
    if len(files) > MAX_FILES:
        raise HTTPException(400, f"Upload at most {MAX_FILES} PDFs at a time.")
    lib = get_library(library, create=True)
    added, errors = [], []
    for f in files:
        data = await f.read()
        if not f.filename.lower().endswith(".pdf") or not data.startswith(b"%PDF"):
            errors.append(f"{f.filename}: not a PDF")
            continue
        if len(data) > MAX_FILE_MB * 1024 * 1024:
            errors.append(f"{f.filename}: larger than {MAX_FILE_MB} MB")
            continue
        try:
            pages = load_pdf(data, f.filename)
        except Exception as e:  # damaged or encrypted PDF
            errors.append(f"{f.filename}: could not read ({type(e).__name__})")
            continue
        if not pages:
            errors.append(f"{f.filename}: no text found (scanned PDFs need OCR)")
            continue
        n_chunks = lib.add_document(pages, data)
        added.append({"doc_id": pages[0].doc_id, "title": pages[0].title, "pages": len(pages), "chunks": n_chunks})
    return {"library": library, "added": added, "errors": errors, "documents": list(lib.documents.values())}


@app.delete("/documents/{doc_id}")
def delete_document(doc_id: str, library: str = Query(...)):
    if library == "sample":
        raise HTTPException(403, "The sample library is read-only.")
    get_library(library).remove_document(doc_id)
    return {"deleted": doc_id}


class ChatTurn(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str = Field(max_length=8000)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    library: str = "sample"
    history: list[ChatTurn] = []
    doc_ids: list[str] | None = None


@app.post("/chat")
def chat(req: ChatRequest):
    """Streams newline-delimited JSON events: status, token, sources, done (or error)."""
    lib = get_library(req.library)

    def events():
        for event in answer_stream(lib, req.question, history=[t.model_dump() for t in req.history],
                                   doc_ids=req.doc_ids or None):
            yield json.dumps(event, ensure_ascii=False) + "\n"

    return StreamingResponse(events(), media_type="application/x-ndjson")


@app.get("/page.png")
def page_image(library: str, doc_id: str, page: int = Query(ge=1), width: int = Query(900, ge=200, le=1600)):
    """Renders one PDF page so the user can check the cited passage in context."""
    import pypdfium2 as pdfium

    lib = get_library(library)
    data = lib.pdf_bytes.get(doc_id)
    if data is None:
        raise HTTPException(404, "Document not found.")
    pdf = pdfium.PdfDocument(data)
    if page > len(pdf):
        raise HTTPException(404, "Page not found.")
    pdf_page = pdf[page - 1]
    scale = width / pdf_page.get_width()
    image = pdf_page.render(scale=scale).to_pil()
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return Response(buf.getvalue(), media_type="image/png")
