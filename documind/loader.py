"""Load PDFs into pages of clean text, keeping the page number of every page."""
import hashlib
import io
import re
from dataclasses import dataclass

from pypdf import PdfReader


@dataclass
class Page:
    doc_id: str      # short stable id, e.g. "indg214" or "a1b2c3d4"
    title: str       # file name without .pdf
    page: int        # 1-based PDF page number (what a PDF viewer shows)
    text: str


def clean_text(text: str) -> str:
    """Tidy text extracted from a PDF while keeping paragraph breaks."""
    text = text.replace("­", "")                          # soft hyphens
    text = re.sub(r"[■▪•]", "•", text)  # bullet glyphs
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)               # words split across lines
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def doc_id_for(name: str, data: bytes) -> str:
    stem = re.sub(r"\.pdf$", "", name, flags=re.I)
    slug = re.sub(r"[^a-z0-9]+", "-", stem.lower()).strip("-")[:40] or "doc"
    return f"{slug}-{hashlib.sha1(data).hexdigest()[:6]}"


def load_pdf(data: bytes, name: str, doc_id: str | None = None) -> list[Page]:
    """Read a PDF (as bytes) and return one Page per page that has text."""
    reader = PdfReader(io.BytesIO(data))
    title = re.sub(r"\.pdf$", "", name, flags=re.I)
    doc_id = doc_id or doc_id_for(name, data)
    pages = []
    for number, page in enumerate(reader.pages, start=1):
        text = clean_text(page.extract_text() or "")
        if len(text) > 20:          # skip blank or image-only pages
            pages.append(Page(doc_id, title, number, text))
    return pages
