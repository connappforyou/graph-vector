from qdrant_client import QdrantClient
from qdrant_client.models import (
    VectorParams,
    Distance,
    PointStruct,
)

from config import (
    QDRANT_URL,
    QDRANT_API_KEY,
    COLLECTION_NAME,
)


client = QdrantClient(
    url=QDRANT_URL,
    api_key=QDRANT_API_KEY,
)


def create_collection(vector_size):
    """
    Create the Qdrant collection if it does not already exist.
    """

    collections = client.get_collections().collections
    names = [c.name for c in collections]

    if COLLECTION_NAME not in names:
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(
                size=vector_size,
                distance=Distance.COSINE,
            ),
        )
        print(f"Collection '{COLLECTION_NAME}' created.")
    else:
        print(f"Collection '{COLLECTION_NAME}' already exists.")


def upload_vectors(chunks, embeddings):
    """
    Upload document chunks and their embeddings to Qdrant.
    """

    points = []

    for idx, (text, vector) in enumerate(zip(chunks, embeddings)):
        points.append(
            PointStruct(
                id=idx,
                vector=vector.tolist(),
                payload={
                    "text": text,
                },
            )
        )

    client.upsert(
        collection_name=COLLECTION_NAME,
        points=points,
        wait=True,
    )

    print(f"{len(points)} vectors uploaded.")


def search_vectors(query_vector, limit=5):
    """
    Search for similar vectors using the latest Qdrant API.
    """

    response = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector.tolist(),
        limit=limit,
        with_payload=True,
    )

    return response.points