from neo4j import GraphDatabase

from config import (
    NEO4J_URI,
    NEO4J_USERNAME,
    NEO4J_PASSWORD,
)


driver = GraphDatabase.driver(
    NEO4J_URI,
    auth=(NEO4J_USERNAME, NEO4J_PASSWORD),
)


def upload_document(document_name, chunks):

    with driver.session() as session:

        session.run(
            """
            MERGE (d:Document {name:$name})
            """,
            name=document_name,
        )

        previous = None

        for idx, chunk in enumerate(chunks):

            session.run(
                """
                MATCH (d:Document {name:$doc})

                MERGE (c:Chunk {id:$id})

                SET c.text=$text

                MERGE (d)-[:HAS_CHUNK]->(c)
                """,
                doc=document_name,
                id=idx,
                text=chunk,
            )

            if previous is not None:

                session.run(
                    """
                    MATCH (a:Chunk {id:$a})

                    MATCH (b:Chunk {id:$b})

                    MERGE (a)-[:NEXT]->(b)
                    """,
                    a=previous,
                    b=idx,
                )

            previous = idx

    print("Graph uploaded successfully.")

def execute_query(cypher, parameters=None):

    with driver.session() as session:

        result = session.run(
            cypher,
            parameters or {}
        )

        return [record.data() for record in result]


def get_all_documents():

    query = """
    MATCH (d:Document)
    RETURN d.name AS document
    """

    return execute_query(query)


def get_all_chunks():

    query = """
    MATCH (c:Chunk)
    RETURN c.id AS id,
           c.text AS text
    ORDER BY id
    """

    return execute_query(query)


def get_document_chunks(document_name):

    query = """
    MATCH (d:Document {name:$name})-[:HAS_CHUNK]->(c)

    RETURN c.id AS id,
           c.text AS text

    ORDER BY c.id
    """

    return execute_query(
        query,
        {"name": document_name}
    )
