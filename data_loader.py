from llama_index.readers.file import PDFReader
from llama_index.core.node_parser import SentenceSplitter
import requests

# -----------------------------
# Config
# -----------------------------

OLLAMA_URL = "http://localhost:11434/api/embed"
EMBED_MODEL = "nomic-embed-text"

splitter = SentenceSplitter(
    chunk_size=1000,
    chunk_overlap=200,
)

# -----------------------------
# PDF Loading + Chunking
# -----------------------------

def load_and_chunk_pdf(path: str) -> list[str]:
    docs = PDFReader().load_data(file=path)

    texts = [
        d.text
        for d in docs
        if getattr(d, "text", None)
    ]

    chunks = []

    for text in texts:
        chunks.extend(
            splitter.split_text(text)
        )

    return chunks

# -----------------------------
# Embeddings
# -----------------------------

def embed_texts(texts: list[str]) -> list[list[float]]:
    response = requests.post(
        OLLAMA_URL,
        json={
            "model": EMBED_MODEL,
            "input": texts,
        },
        timeout=120,
    )

    response.raise_for_status()

    data = response.json()

    return data["embeddings"]

# -----------------------------
# Example Usage
# -----------------------------

if __name__ == "__main__":

    chunks = load_and_chunk_pdf("sample.pdf")

    print(f"Total chunks: {len(chunks)}")

    embeddings = embed_texts(chunks)

    print(f"Total embeddings: {len(embeddings)}")

    print(f"Embedding dimension: {len(embeddings[0])}")