from services.llm import ask_llm


def generate_cypher(question):

    prompt = f"""
You are a Neo4j expert.

The graph contains:

(:Document)
(:Chunk)

Relationships:

(Document)-[:HAS_CHUNK]->(Chunk)

Chunk properties:

id
text

Return ONLY a Cypher query.

Do not explain anything.

Question:

{question}
"""

    return ask_llm(prompt, [])