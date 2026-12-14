"""Builds document libraries: the bundled sample documents, or a user's uploads."""
from pathlib import Path

from .config import SAMPLE_DOCS_DIR
from .index import DocumentIndex
from .loader import load_pdf

SAMPLE_TITLES = {
    "indg36": "Working with display screen equipment (DSE)",
    "indg143": "Manual handling at work",
    "indg214": "First aid at work – your questions answered",
    "indg244": "Workplace health, safety and welfare",
    "indg293": "Welfare at work",
    "indg345": "Health and safety training",
    "indg430": "How to tackle work-related stress",
    "indg453": "Reporting accidents and incidents at work (RIDDOR)",
    "indg73": "Protecting lone workers",
}


def build_sample_index(strategy: str = "recursive", docs_dir: Path = SAMPLE_DOCS_DIR) -> DocumentIndex:
    index = DocumentIndex(strategy, name=f"sample-{strategy}")
    for pdf in sorted(docs_dir.glob("*.pdf")):
        data = pdf.read_bytes()
        pages = load_pdf(data, f"{pdf.stem}.pdf", doc_id=pdf.stem)
        title = f"{pdf.stem.upper()} – {SAMPLE_TITLES.get(pdf.stem, pdf.stem)}"
        for p in pages:
            p.title = title
        index.add_document(pages, data)
    return index
