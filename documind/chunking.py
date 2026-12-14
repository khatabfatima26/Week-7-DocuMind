"""The two chunking strategies compared in the evaluation.

Both split each page separately, so every chunk keeps exactly one page number
(this is what makes page citations reliable).

* ``fixed``     - naive baseline: cut the text every 1,000 characters, no overlap.
                  Chunks often end mid-sentence.
* ``recursive`` - LangChain's RecursiveCharacterTextSplitter: ~600 characters with
                  120 characters of overlap, preferring to split at paragraph,
                  line and sentence boundaries.
"""
from dataclasses import dataclass

from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter

from .loader import Page

STRATEGIES = {
    "fixed": dict(chunk_size=1000, chunk_overlap=0),
    "recursive": dict(chunk_size=600, chunk_overlap=120),
}


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    page: int
    text: str


def make_splitter(strategy: str):
    params = STRATEGIES[strategy]
    if strategy == "fixed":
        # separator="" -> split purely by character count
        return CharacterTextSplitter(separator="", strip_whitespace=True, **params)
    return RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", ". ", "; ", ", ", " ", ""], keep_separator="end", **params)


def chunk_pages(pages: list[Page], strategy: str = "recursive") -> list[Chunk]:
    splitter = make_splitter(strategy)
    chunks = []
    for page in pages:
        text = page.text if strategy == "recursive" else " ".join(page.text.split())
        for i, piece in enumerate(splitter.split_text(text)):
            piece = piece.strip()
            if len(piece) >= 30:
                chunks.append(Chunk(f"{page.doc_id}:p{page.page}:c{i}", page.doc_id, page.title, page.page, piece))
    return chunks
