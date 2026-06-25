# graph-vector
# PDF RAG Pipelines — Python

Two progressive pipelines for querying PDFs with LLMs.

---

## 01_qdrant_rag.py — Vector RAG

```
PDF ──► Text Extraction ──► Chunking ──► Embeddings ──► Qdrant ──► Claude LLM
```

**What it does:**
- Extracts text with `pdfplumber`
- Splits into overlapping chunks (500 chars, 50 overlap)
- Embeds with `sentence-transformers` (all-MiniLM-L6-v2, runs locally, no API key needed)
- Stores vectors + text in **Qdrant**
- At query time: embeds the question → nearest-neighbour search → feeds top-5 chunks to **Claude**

**Install:**
```bash
pip install pypdf pdfplumber qdrant-client sentence-transformers anthropic python-dotenv
```

**Run:**
```bash
ANTHROPIC_API_KEY=sk-... python 01_qdrant_rag.py
```

---

## 02_graph_rag_qdrant_neo4j.py — Graph RAG (Dual Store)

```
PDF ──► Text Extraction ──► Chunking ──┬──► Embeddings ──► Qdrant
                                        │
                                        └──► NER (spaCy) ──► Neo4j Graph
                                                                  │
                                                     Entity nodes, Chunk nodes,
                                                     CO_OCCURS_WITH edges

Query ──► Vector Search (Qdrant) ──┐
      ──► Graph Search (Cypher) ───┴──► Claude LLM (combined context)
```

**Graph schema:**
```
(:Document)  ──HAS_PAGE──►  (:Page)  ──HAS_CHUNK──►  (:Chunk)
                                                          │
                                                     MENTIONS
                                                          ▼
                                                      (:Entity)
                                                          │
                                                   CO_OCCURS_WITH
                                                          ▼
                                                      (:Entity)
```

**Install:**
```bash
pip install pypdf pdfplumber qdrant-client sentence-transformers \
            anthropic neo4j spacy python-dotenv
python -m spacy download en_core_web_sm
```

**Services (Docker):**
```bash
# Qdrant
docker run -p 6333:6333 qdrant/qdrant

# Neo4j
docker run -p 7474:7474 -p 7687:7687 \
  -e NEO4J_AUTH=neo4j/password neo4j:latest
```

**Run:**
```bash
NEO4J_URI=bolt://localhost:7687 \
NEO4J_PASSWORD=password \
QDRANT_URL=http://localhost:6333 \
ANTHROPIC_API_KEY=sk-... \
python 02_graph_rag_qdrant_neo4j.py
```

**Special commands at the prompt:**
- `cypher` — enter raw Cypher to query Neo4j directly
- `exit` / `quit` — end the session

---

## Environment variables (.env)

```
ANTHROPIC_API_KEY=sk-ant-...
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=password
QDRANT_URL=http://localhost:6333   # omit for in-memory mode
```

---

## Key design decisions

| | Script 1 (Qdrant RAG) | Script 2 (Graph RAG) |
|---|---|---|
| Storage | Qdrant (vectors) | Qdrant + Neo4j |
| Retrieval | Semantic similarity | Semantic + entity graph |
| Entities | — | spaCy NER (PERSON, ORG, GPE, …) |
| Context to LLM | Top-K chunks | Vector chunks + graph chunks + related entities |
| Qdrant mode | `:memory:` (dev) | Configurable via `QDRANT_URL` |

**Why Graph RAG over plain RAG?**
- Finds answers that *relate* entities across chunks even when the question wording doesn't match
- Surfaces co-occurring entities that enrich the LLM context
- Lets you run structured Cypher queries alongside natural-language questions
