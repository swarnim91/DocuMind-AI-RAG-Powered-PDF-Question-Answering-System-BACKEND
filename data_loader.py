from functools import lru_cache
from pathlib import Path

from llama_index.core.node_parser import SentenceSplitter
from llama_index.readers.file import PDFReader
from sentence_transformers import SentenceTransformer

EMBED_DIM = 384
splitter = SentenceSplitter(chunk_size=1000, chunk_overlap=200)


@lru_cache(maxsize=1)
def _get_embedding_model() -> SentenceTransformer:
    return SentenceTransformer("all-MiniLM-L6-v2")


def load_and_chunk_pdf(path: str | Path) -> list[str]:
    pdf_file = Path(path)
    if not pdf_file.is_file():
        raise FileNotFoundError(f"PDF file not found: {pdf_file}")

    docs = PDFReader().load_data(file=pdf_file)
    texts = [d.text for d in docs if getattr(d, "text", None)]
    chunks: list[str] = []
    for t in texts:
        chunks.extend(splitter.split_text(t))
    return chunks


def embed_texts(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    vectors = _get_embedding_model().encode(texts)
    return vectors.tolist()