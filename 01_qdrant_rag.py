"""
PDF → Text Extraction → Qdrant Vector DB → LLM Query (RAG)
============================================================
Dependencies:
    pip install pypdf pdfplumber qdrant-client sentence-transformers anthropic python-dotenv
"""

import os
import uuid
from pathlib import Path
from dotenv import load_dotenv

import pdfplumber
from pypdf import PdfReader

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

from sentence_transformers import SentenceTransformer
import anthropic

load_dotenv()

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
PDF_PATH        = "document.pdf"          # <-- your PDF file
COLLECTION_NAME = "pdf_chunks"
CHUNK_SIZE      = 500                     # characters per chunk
CHUNK_OVERLAP   = 50
EMBED_MODEL     = "all-MiniLM-L6-v2"     # fast, local, 384-dim
TOP_K           = 5                       # retrieved chunks per query

# Qdrant: local in-memory (for dev) or point to your server
# client = QdrantClient(url="http://localhost:6333")   # remote
client = QdrantClient(":memory:")                      # in-memory / dev


# ─────────────────────────────────────────────
# STEP 1 — Extract text from PDF
# ─────────────────────────────────────────────
def extract_text_from_pdf(pdf_path: str) -> str:
    """Extract full text using pdfplumber (layout-aware)."""
    text = ""
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages):
            page_text = page.extract_text() or ""
            text += f"\n--- Page {i + 1} ---\n{page_text}"
    return text


# ─────────────────────────────────────────────
# STEP 2 — Chunk text
# ─────────────────────────────────────────────
def chunk_text(text: str, chunk_size: int = CHUNK_SIZE,
               overlap: int = CHUNK_OVERLAP) -> list[dict]:
    """Split text into overlapping chunks with metadata."""
    chunks = []
    start = 0
    idx = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append({
            "id":    str(uuid.uuid4()),
            "index": idx,
            "text":  chunk.strip(),
        })
        start += chunk_size - overlap
        idx += 1
    return chunks


# ─────────────────────────────────────────────
# STEP 3 — Embed + store in Qdrant
# ─────────────────────────────────────────────
def build_vector_store(chunks: list[dict], embedder: SentenceTransformer):
    """Create Qdrant collection and upsert all chunks."""
    dim = embedder.get_sentence_embedding_dimension()

    # Create (or recreate) the collection
    client.recreate_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
    )

    texts = [c["text"] for c in chunks]
    vectors = embedder.encode(texts, show_progress_bar=True).tolist()

    points = [
        PointStruct(
            id=i,
            vector=vectors[i],
            payload={"text": chunks[i]["text"], "chunk_index": chunks[i]["index"]},
        )
        for i in range(len(chunks))
    ]
    client.upsert(collection_name=COLLECTION_NAME, points=points)
    print(f"✅  Stored {len(points)} chunks in Qdrant collection '{COLLECTION_NAME}'")


# ─────────────────────────────────────────────
# STEP 4 — Retrieve relevant chunks
# ─────────────────────────────────────────────
def retrieve(query: str, embedder: SentenceTransformer, top_k: int = TOP_K) -> list[str]:
    """Embed the query and fetch top-k similar chunks."""
    q_vec = embedder.encode(query).tolist()
    results = client.search(
        collection_name=COLLECTION_NAME,
        query_vector=q_vec,
        limit=top_k,
    )
    return [r.payload["text"] for r in results]


# ─────────────────────────────────────────────
# STEP 5 — Generate answer with Claude
# ─────────────────────────────────────────────
def ask_llm(query: str, context_chunks: list[str]) -> str:
    """Build a RAG prompt and call Claude."""
    context = "\n\n---\n\n".join(context_chunks)
    prompt = f"""You are a helpful assistant. Answer the question using ONLY
the provided context. If the answer is not in the context, say so clearly.

CONTEXT:
{context}

QUESTION:
{query}

ANSWER:"""

    llm = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    response = llm.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.content[0].text


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    print("=== PDF → Qdrant RAG Pipeline ===\n")

    # 1. Extract
    print(f"📄 Extracting text from {PDF_PATH}...")
    text = extract_text_from_pdf(PDF_PATH)
    print(f"   Extracted {len(text):,} characters\n")

    # 2. Chunk
    chunks = chunk_text(text)
    print(f"✂️  Split into {len(chunks)} chunks\n")

    # 3. Embed + store
    print("🔢 Loading embedding model...")
    embedder = SentenceTransformer(EMBED_MODEL)
    build_vector_store(chunks, embedder)
    print()

    # 4 & 5. Interactive Q&A loop
    print("💬 Ready! Type your questions (or 'exit' to quit)\n")
    while True:
        query = input("Question: ").strip()
        if query.lower() in {"exit", "quit", "q"}:
            break
        if not query:
            continue

        print("🔍 Retrieving relevant chunks...")
        context = retrieve(query, embedder)

        print("🤖 Generating answer...\n")
        answer = ask_llm(query, context)
        print(f"Answer:\n{answer}\n")
        print("-" * 60 + "\n")


if __name__ == "__main__":
    main()
