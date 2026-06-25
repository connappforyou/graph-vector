"""
PDF → Qdrant Vector DB  +  Neo4j Knowledge Graph → LLM Query (Graph RAG)
==========================================================================
Dependencies:
    pip install pypdf pdfplumber qdrant-client sentence-transformers \
                anthropic neo4j spacy python-dotenv
    python -m spacy download en_core_web_sm

Services needed (Docker quick-start):
    # Qdrant
    docker run -p 6333:6333 qdrant/qdrant

    # Neo4j
    docker run -p 7474:7474 -p 7687:7687 \
        -e NEO4J_AUTH=neo4j/password neo4j:latest
"""

import os
import uuid
import re
from pathlib import Path
from collections import defaultdict
from dotenv import load_dotenv

import pdfplumber
import spacy

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from sentence_transformers import SentenceTransformer

from neo4j import GraphDatabase
import anthropic

load_dotenv()

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
PDF_PATH        = "document.pdf"
COLLECTION_NAME = "pdf_chunks_graph"
CHUNK_SIZE      = 500
CHUNK_OVERLAP   = 50
EMBED_MODEL     = "all-MiniLM-L6-v2"
TOP_K           = 5

NEO4J_URI      = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER     = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password")

# Qdrant (use ":memory:" for local dev, or point to your server)
QDRANT_URL     = os.getenv("QDRANT_URL", ":memory:")


# ─────────────────────────────────────────────
# CLIENTS
# ─────────────────────────────────────────────
qdrant = QdrantClient(QDRANT_URL) if QDRANT_URL != ":memory:" else QdrantClient(":memory:")
neo4j_driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
nlp = spacy.load("en_core_web_sm")


# ─────────────────────────────────────────────
# STEP 1 — Extract text
# ─────────────────────────────────────────────
def extract_text_from_pdf(pdf_path: str) -> list[dict]:
    """Extract text page-by-page, returning list of page dicts."""
    pages = []
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages):
            text = page.extract_text() or ""
            pages.append({"page": i + 1, "text": text.strip()})
    return pages


# ─────────────────────────────────────────────
# STEP 2 — Chunk
# ─────────────────────────────────────────────
def chunk_pages(pages: list[dict]) -> list[dict]:
    """Chunk each page's text with overlap, preserving page metadata."""
    chunks = []
    for page in pages:
        text = page["text"]
        start = 0
        while start < len(text):
            end = start + CHUNK_SIZE
            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append({
                    "id":   str(uuid.uuid4()),
                    "text": chunk_text,
                    "page": page["page"],
                })
            start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks


# ─────────────────────────────────────────────
# STEP 3 — Store in Qdrant
# ─────────────────────────────────────────────
def store_in_qdrant(chunks: list[dict], embedder: SentenceTransformer):
    dim = embedder.get_sentence_embedding_dimension()
    qdrant.recreate_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
    )

    texts   = [c["text"] for c in chunks]
    vectors = embedder.encode(texts, show_progress_bar=True).tolist()

    points = [
        PointStruct(
            id=i,
            vector=vectors[i],
            payload={"chunk_id": chunks[i]["id"],
                     "text":     chunks[i]["text"],
                     "page":     chunks[i]["page"]},
        )
        for i in range(len(chunks))
    ]
    qdrant.upsert(collection_name=COLLECTION_NAME, points=points)
    print(f"✅  Qdrant: stored {len(points)} chunks")


# ─────────────────────────────────────────────
# STEP 4 — Build Neo4j graph
# ─────────────────────────────────────────────
def extract_entities(text: str) -> list[tuple[str, str]]:
    """Return (entity_text, entity_label) pairs using spaCy NER."""
    doc = nlp(text[:1000])   # cap to keep it fast
    seen = set()
    entities = []
    for ent in doc.ents:
        key = (ent.text.strip(), ent.label_)
        if key not in seen and len(ent.text.strip()) > 1:
            seen.add(key)
            entities.append(key)
    return entities


def store_in_neo4j(chunks: list[dict]):
    """
    Graph schema:
        (:Document {id, path})
        (:Page {page_num})
        (:Chunk {id, text, page_num})
        (:Entity {name, type})

        (Document)-[:HAS_PAGE]->(Page)
        (Page)-[:HAS_CHUNK]->(Chunk)
        (Chunk)-[:MENTIONS]->(Entity)
        (Entity)-[:CO_OCCURS_WITH]->(Entity)   ← within same chunk
    """
    with neo4j_driver.session() as session:
        # Clear old data for this document
        session.run("MATCH (n) DETACH DELETE n")

        # Create Document node
        doc_id = str(uuid.uuid4())
        session.run(
            "CREATE (:Document {id: $id, path: $path})",
            id=doc_id, path=PDF_PATH
        )

        for chunk in chunks:
            page_num   = chunk["page"]
            chunk_id   = chunk["id"]
            chunk_text = chunk["text"]

            # Merge Page node
            session.run(
                """
                MERGE (p:Page {page_num: $page_num})
                WITH p
                MATCH (d:Document {id: $doc_id})
                MERGE (d)-[:HAS_PAGE]->(p)
                """,
                page_num=page_num, doc_id=doc_id
            )

            # Create Chunk node and link to Page
            session.run(
                """
                CREATE (c:Chunk {id: $id, text: $text, page_num: $page_num})
                WITH c
                MATCH (p:Page {page_num: $page_num})
                MERGE (p)-[:HAS_CHUNK]->(c)
                """,
                id=chunk_id, text=chunk_text, page_num=page_num
            )

            # Extract entities and link
            entities = extract_entities(chunk_text)
            entity_names = []
            for ent_text, ent_label in entities:
                safe_name = re.sub(r"[^\w\s\-]", "", ent_text)[:100]
                session.run(
                    """
                    MERGE (e:Entity {name: $name, type: $label})
                    WITH e
                    MATCH (c:Chunk {id: $chunk_id})
                    MERGE (c)-[:MENTIONS]->(e)
                    """,
                    name=safe_name, label=ent_label, chunk_id=chunk_id
                )
                entity_names.append(safe_name)

            # CO_OCCURS_WITH edges between entities in same chunk
            for i, n1 in enumerate(entity_names):
                for n2 in entity_names[i + 1:]:
                    session.run(
                        """
                        MATCH (a:Entity {name: $n1}), (b:Entity {name: $n2})
                        MERGE (a)-[:CO_OCCURS_WITH]->(b)
                        """,
                        n1=n1, n2=n2
                    )

        print("✅  Neo4j: graph built successfully")


# ─────────────────────────────────────────────
# STEP 5 — Vector retrieval
# ─────────────────────────────────────────────
def vector_retrieve(query: str, embedder: SentenceTransformer) -> list[str]:
    q_vec = embedder.encode(query).tolist()
    results = qdrant.search(
        collection_name=COLLECTION_NAME,
        query_vector=q_vec,
        limit=TOP_K,
    )
    return [r.payload["text"] for r in results]


# ─────────────────────────────────────────────
# STEP 6 — Graph retrieval (Cypher)
# ─────────────────────────────────────────────
def graph_retrieve(query: str) -> dict:
    """
    Extracts entities from the query, then:
      - Finds chunks mentioning those entities
      - Finds co-occurring related entities
      - Returns graph context as structured data
    """
    query_doc = nlp(query)
    query_entities = [ent.text.strip() for ent in query_doc.ents]

    result = {"chunks": [], "related_entities": [], "query_entities": query_entities}

    if not query_entities:
        return result

    with neo4j_driver.session() as session:
        # Chunks that mention the queried entities
        res = session.run(
            """
            MATCH (e:Entity)-[:CO_OCCURS_WITH*0..1]-(related:Entity)
            WHERE any(qe IN $entities WHERE toLower(e.name) CONTAINS toLower(qe))
            WITH collect(DISTINCT related.name)[..10] AS related_names
            MATCH (c:Chunk)-[:MENTIONS]->(e2:Entity)
            WHERE any(qe IN $entities WHERE toLower(e2.name) CONTAINS toLower(qe))
            RETURN DISTINCT c.text AS text, related_names
            LIMIT 5
            """,
            entities=query_entities,
        )
        for record in res:
            result["chunks"].append(record["text"])
            result["related_entities"].extend(record["related_names"])

        result["related_entities"] = list(set(result["related_entities"]))

    return result


# ─────────────────────────────────────────────
# STEP 7 — Answer with Claude (Graph RAG)
# ─────────────────────────────────────────────
def ask_llm_graph(query: str, vector_chunks: list[str], graph_data: dict) -> str:
    vector_context = "\n\n---\n\n".join(vector_chunks) if vector_chunks else "None"
    graph_context  = "\n\n---\n\n".join(graph_data["chunks"]) if graph_data["chunks"] else "None"
    related        = ", ".join(graph_data["related_entities"][:15]) or "None found"
    detected       = ", ".join(graph_data["query_entities"]) or "None detected"

    prompt = f"""You are a helpful assistant with access to two sources of context:
1. Vector search results (semantically similar passages)
2. Knowledge graph results (passages linked to entities in your question)

Use BOTH sources to provide the most accurate and complete answer. 
If information isn't found in either, say so clearly.

═══ VECTOR SEARCH CONTEXT ═══
{vector_context}

═══ GRAPH SEARCH CONTEXT ═══
Detected entities in your question: {detected}
Related entities from graph: {related}

Relevant chunks from graph:
{graph_context}

═══ QUESTION ═══
{query}

═══ ANSWER ═══"""

    llm = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    response = llm.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.content[0].text


# ─────────────────────────────────────────────
# CYPHER QUERY HELPER — run raw Cypher
# ─────────────────────────────────────────────
def run_cypher(cypher: str, params: dict = None) -> list[dict]:
    """Utility to run arbitrary Cypher and get results as dicts."""
    with neo4j_driver.session() as session:
        result = session.run(cypher, **(params or {}))
        return [dict(r) for r in result]


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    print("=== PDF → Qdrant + Neo4j Graph RAG Pipeline ===\n")

    # 1. Extract
    print(f"📄 Extracting text from '{PDF_PATH}'...")
    pages = extract_text_from_pdf(PDF_PATH)
    total_chars = sum(len(p["text"]) for p in pages)
    print(f"   {len(pages)} pages, {total_chars:,} characters\n")

    # 2. Chunk
    chunks = chunk_pages(pages)
    print(f"✂️  {len(chunks)} chunks created\n")

    # 3. Embed
    print("🔢 Loading embedding model...")
    embedder = SentenceTransformer(EMBED_MODEL)

    # 4a. Store in Qdrant
    print("📦 Storing in Qdrant...")
    store_in_qdrant(chunks, embedder)

    # 4b. Store in Neo4j
    print("\n🕸️  Building Neo4j knowledge graph...")
    store_in_neo4j(chunks)

    # Quick graph stats
    stats = run_cypher("""
        MATCH (c:Chunk) WITH count(c) AS chunks
        MATCH (e:Entity) WITH chunks, count(e) AS entities
        MATCH ()-[r:CO_OCCURS_WITH]->() WITH chunks, entities, count(r) AS rels
        RETURN chunks, entities, rels
    """)
    if stats:
        s = stats[0]
        print(f"   Graph stats — Chunks: {s['chunks']}, "
              f"Entities: {s['entities']}, Co-occurrence edges: {s['rels']}\n")

    # 5. Interactive Q&A loop
    print("💬 Graph RAG ready! Ask questions (type 'cypher' to run Cypher, 'exit' to quit)\n")
    while True:
        query = input("Question: ").strip()
        if query.lower() in {"exit", "quit", "q"}:
            break
        if not query:
            continue

        # Special mode: raw Cypher
        if query.lower() == "cypher":
            cypher = input("Cypher: ").strip()
            if cypher:
                rows = run_cypher(cypher)
                for row in rows:
                    print(row)
            continue

        print("🔍 Vector search...")
        v_chunks = vector_retrieve(query, embedder)

        print("🕸️  Graph search...")
        g_data = graph_retrieve(query)

        print("🤖 Generating answer...\n")
        answer = ask_llm_graph(query, v_chunks, g_data)
        print(f"Answer:\n{answer}\n")
        print("-" * 60 + "\n")


if __name__ == "__main__":
    main()
